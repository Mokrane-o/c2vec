#include "core/rvv_transformer.h"
#include "core/OperationMatcher.h"
#include "utils/ast_analyzer.h"
#include "core/pattern_detector.h"
#include "generators/math/operations_generator.h"
#include "generators/core/vector_generator.h"
#include "generators/activations/softmax_generator.h"
#include "transformers/function_transformers.h"
#include "core/generator_factory.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/Rewrite/Core/Rewriter.h"
#include <memory>
#include <set>
#include <unordered_map>

using namespace clang;
using namespace clang::ast_matchers;

namespace {

bool shouldSkipFunctionByName(const std::string &funcName) {
    if (funcName.find("node_") != 0) {
        return false; // Never skip handwritten custom C functions (not emitted by ONNX2C)
    }
    return funcName.find("Softmax") != std::string::npos ||
           funcName.find("Concat") != std::string::npos ||
           funcName.find("Split") != std::string::npos ||
            funcName.find("input_cast") != std::string::npos ||
           funcName.find("bilinear") != std::string::npos ||
           funcName.find("Gather") != std::string::npos ||
           funcName.find("Scatter") != std::string::npos ||
           funcName.find("Squeeze") != std::string::npos ||
           funcName.find("Unsqueeze") != std::string::npos;
}

std::vector<std::string> computeScalarParams(
    const FunctionDecl *FD,
    const std::map<std::string, std::vector<std::string>> &arrayDims) {
    std::vector<std::string> scalars;
    scalars.reserve(FD->param_size());
    for (const auto *Param : FD->parameters()) {
        QualType QT = Param->getType();
        std::string paramName = Param->getNameAsString();

        if (QT->isFloatingType() || QT->isIntegerType()) {
            scalars.push_back(paramName);
            continue;
        }

        if (QT->isArrayType()) {
            const ArrayType *AT = QT->getAsArrayTypeUnsafe();
            if (AT && AT->getElementType()->isFloatingType()) {
                if (const ConstantArrayType *CAT = dyn_cast<ConstantArrayType>(AT)) {
                    if (CAT->getSize() == 1) {
                        scalars.push_back(paramName);
                        continue;
                    }
                }
            }
        }

        if (QT->isPointerType() && QT->getPointeeType()->isFloatingType()) {
            auto it = arrayDims.find(paramName);
            if (it != arrayDims.end() && it->second.size() == 1 && it->second[0] == "1") {
                scalars.push_back(paramName);
            }
        }
    }
    return scalars;
}

const FunctionDecl *findEnclosingFunction(const Stmt *S, ASTContext &Ctx) {
    auto parents = Ctx.getParents(*S);
    while (!parents.empty()) {
        if (const FunctionDecl *FD = parents[0].get<FunctionDecl>()) {
            return FD;
        }
        parents = Ctx.getParents(parents[0]);
    }
    return nullptr;
}

} // namespace

class Transformer : public MatchFinder::MatchCallback {
public:
    Transformer(Rewriter &R) : TheRewriter(R), analyzer(R) {}

    void run(const MatchFinder::MatchResult &Result) override {
        const ForStmt *FS = Result.Nodes.getNodeAs<ForStmt>("innermostLoop");
        if (!FS) return;

        // Look UP to find the top of the nest that only contains this path
        const ForStmt *Current = FS;
        const ForStmt *TopLoop = FS;

        while (true) {
            const ForStmt *Parent = nullptr;
            auto parents = Result.Context->getParents(*Current);
            while (!parents.empty()) {
                if (const ForStmt *P = parents[0].get<ForStmt>()) {
                    Parent = P;
                    break;
                }
                if (parents[0].get<FunctionDecl>()) break;
                parents = Result.Context->getParents(parents[0]);
            }

            if (!Parent) break;

            // Check if Parent has other loops besides the one we are coming from
            bool hasOthers = false;
            if (const CompoundStmt *CS = dyn_cast_or_null<CompoundStmt>(Parent->getBody())) {
                for (const Stmt *S : CS->body()) {
                    if (const ForStmt *Other = dyn_cast<ForStmt>(S)) {
                        if (Other != Current) {
                            hasOthers = true;
                            break;
                        }
                    }
                }
            }

            if (hasOthers) break;
            Current = Parent;
            TopLoop = Parent;
        }

        // Avoid double processing if we already replaced an ancestor
        SourceLocation StartLoc = TopLoop->getBeginLoc();
        if (ProcessedLocs.count(StartLoc.getRawEncoding())) return;

        // Get function context early so we can skip without heavy loop analysis.
        const FunctionDecl *FD = findEnclosingFunction(TopLoop, *Result.Context);
        if (!FD) return;
        if (shouldSkipFunction(FD)) {
            return;
        }

        std::string functionSource;
        if (const Stmt *Body = FD->getBody()) {
            functionSource = getSourceText(Body->getSourceRange(), TheRewriter.getSourceMgr(), TheRewriter.getLangOpts());
        }

        LoopPatternAnalysis la = analyzer.analyzeLoopPrimitives(TopLoop, *Result.Context);
        if (la.nest.empty()) return;

        const FunctionMeta &meta = getFunctionMeta(FD);
        if (!meta.valid) {
            return;
        }

        OperationAnalysis op = detector.detectOperation(la, meta.scalars, meta.arrayDims);
        op.originalLoopSource = functionSource;
        op.functionName = FD->getNameAsString();

        const std::string funcName = FD->getNameAsString();

        auto populateArrayRolesFromAccesses = [&](OperationAnalysis &target) {
            size_t bestWriteRank = 0;
            if (target.outputArray.empty()) {
                for (const auto &acc : la.memoryAccesses) {
                    if (acc.arrayName.empty() || !acc.isWrite) continue;
                    if (!acc.indexExpressions.empty() && acc.indexExpressions.size() >= bestWriteRank) {
                        bestWriteRank = acc.indexExpressions.size();
                        target.outputArray = acc.arrayName;
                    }
                }
            }

            if (target.inputArrays.empty()) {
                for (const auto &acc : la.memoryAccesses) {
                    if (acc.arrayName.empty() || acc.isWrite) continue;
                    if (acc.indexExpressions.empty()) continue;
                    if (std::find(target.inputArrays.begin(), target.inputArrays.end(), acc.arrayName) == target.inputArrays.end()) {
                        target.inputArrays.push_back(acc.arrayName);
                    }
                }
            }
        };

        bool hasGoDecl = false;
        bool hasGiDecl = false;
        for (const auto &loop : la.nest) {
            for (const auto &stmt : loop.bodyStatements) {
                if (stmt.find("go") != std::string::npos && stmt.find('=') != std::string::npos) hasGoDecl = true;
                if (stmt.find("gi") != std::string::npos && stmt.find('=') != std::string::npos) hasGiDecl = true;
                if (hasGoDecl && hasGiDecl) break;
            }
            if (hasGoDecl && hasGiDecl) break;
        }

        // Hard fallback: grouped Conv loops generated by onnx2c include go/gi declarations.
        // Route them directly to the grouped-convolution generator even if generic matchers
        // missed classification due loop-var/index simplification.
        if (funcName.find("Conv") != std::string::npos && hasGoDecl && hasGiDecl) {
            if (op.type == OperationType::UNKNOWN || op.type == OperationType::CONVOLUTION) {
                op.type = OperationType::GROUPED_CONV;
            }
            populateArrayRolesFromAccesses(op);
        }

        if (funcName.find("Transpose") != std::string::npos) {
            op.type = OperationType::TRANSPOSE;
            if (op.outputArray.empty() || op.inputArrays.empty()) {
                op.outputArray.clear();
                op.inputArrays.clear();
                for (const auto &acc : la.memoryAccesses) {
                    if (acc.arrayName.empty()) continue;
                    if (acc.isWrite) {
                        if (op.outputArray.empty()) op.outputArray = acc.arrayName;
                    } else if (!acc.indexExpressions.empty()) {
                        if (std::find(op.inputArrays.begin(), op.inputArrays.end(), acc.arrayName) == op.inputArrays.end()) {
                            op.inputArrays.push_back(acc.arrayName);
                        }
                    }
                }
            }
        }

        if (op.type == OperationType::UNKNOWN) {
            bool hasGroupDecls = false;
            bool hasGroupedIndex = false;

            for (const auto &loop : la.nest) {
                for (const auto &stmt : loop.bodyStatements) {
                    if (stmt.find("go") != std::string::npos || stmt.find("gi") != std::string::npos) {
                        hasGroupDecls = true;
                        break;
                    }
                }
                if (hasGroupDecls) break;
            }

            for (const auto &acc : la.memoryAccesses) {
                if (acc.isWrite) continue;
                for (const auto &idx : acc.indexExpressions) {
                    if (idx.find("gi*g") != std::string::npos || idx.find("gi * g") != std::string::npos ||
                        idx.find("(gi*g)") != std::string::npos || idx.find("(gi * g)") != std::string::npos ||
                        idx.find("go*g") != std::string::npos || idx.find("go * g") != std::string::npos) {
                        hasGroupedIndex = true;
                        break;
                    }
                }
                if (hasGroupedIndex) break;
            }

            if (hasGroupDecls && hasGroupedIndex) {
                op.type = OperationType::GROUPED_CONV;
                op.outputArray.clear();
                op.inputArrays.clear();
                populateArrayRolesFromAccesses(op);
            }
        }

        if (op.type == OperationType::UNKNOWN) {
            auto setOpFromFunctionName = [&](OperationType inferredType) {
                op.type = inferredType;
                op.outputArray.clear();
                op.inputArrays.clear();

                auto isFloatLikeParam = [&](const ParmVarDecl *Param, bool &isConstFloat) -> bool {
                    if (!Param) return false;
                    QualType QT = Param->getType();
                    while (true) {
                        if (QT->isArrayType()) {
                            const ArrayType *AT = QT->getAsArrayTypeUnsafe();
                            if (!AT) break;
                            QT = AT->getElementType();
                            continue;
                        }
                        if (QT->isPointerType()) {
                            QT = QT->getPointeeType();
                            continue;
                        }
                        break;
                    }

                    if (!QT->isFloatingType()) return false;
                    isConstFloat = QT.isConstQualified();
                    return true;
                };

                for (const auto *Param : FD->parameters()) {
                    bool isConstFloat = false;
                    if (!isFloatLikeParam(Param, isConstFloat)) continue;
                    const std::string name = Param->getNameAsString();
                    if (name.empty()) continue;

                    if (isConstFloat) {
                        if (std::find(op.inputArrays.begin(), op.inputArrays.end(), name) == op.inputArrays.end()) {
                            op.inputArrays.push_back(name);
                        }
                    } else if (op.outputArray.empty()) {
                        op.outputArray = name;
                    }
                }

                if (!op.outputArray.empty() && !op.inputArrays.empty()) return;

                for (const auto &acc : la.memoryAccesses) {
                    if (acc.arrayName.empty()) continue;
                    if (acc.isWrite) {
                        if (op.outputArray.empty()) op.outputArray = acc.arrayName;
                        continue;
                    }
                    if (acc.indexExpressions.empty()) continue;
                    if (std::find(op.inputArrays.begin(), op.inputArrays.end(), acc.arrayName) == op.inputArrays.end()) {
                        op.inputArrays.push_back(acc.arrayName);
                    }
                }
            };

            if (funcName.find("Resize") != std::string::npos) {
                setOpFromFunctionName(OperationType::RESIZE);
            } else if (funcName.find("Reshape") != std::string::npos) {
                setOpFromFunctionName(OperationType::RESHAPE);
            } else if (funcName.find("Slice") != std::string::npos) {
                setOpFromFunctionName(OperationType::SLICE);
            } else if (funcName.find("Transpose") != std::string::npos) {
                setOpFromFunctionName(OperationType::TRANSPOSE);
            }
        }

        // Populate data types and hyperparameters from configuration (only as fallback)
        op.arrayDataTypes = meta.arrayDataTypes;
        if (op.strideH.empty() || op.strideH == "UNSET") op.strideH = std::to_string(CodegenConfig::convStrideH());
        if (op.strideW.empty() || op.strideW == "UNSET") op.strideW = std::to_string(CodegenConfig::convStrideW());
        if (op.padH.empty() || op.padH == "UNSET") op.padH = std::to_string(CodegenConfig::convPadH());
        if (op.padW.empty() || op.padW == "UNSET") op.padW = std::to_string(CodegenConfig::convPadW());
        if (op.dilationH.empty() || op.dilationH == "UNSET") op.dilationH = "1";
        if (op.dilationW.empty() || op.dilationW == "UNSET") op.dilationW = "1";
        if (op.resizeScale.empty()) op.resizeScale = std::to_string(CodegenConfig::resizeScale());
        if (op.softmaxAxis.empty()) op.softmaxAxis = std::to_string(CodegenConfig::softmaxAxis());
        op.activationClampMin = std::to_string(CodegenConfig::activationClampMin()) + "f";
        op.activationClampMax = std::to_string(CodegenConfig::activationClampMax()) + "f";
        op.loopAnalysis = la;

        std::string rvvCode;
        auto generator = GeneratorFactory::getInstance().createGenerator(op.type);
        if (generator) {
            generator->updateTypeInfo(op);
            rvvCode = generator->generate(op, meta.arrayDims);
        }

        if (!rvvCode.empty()) {
            // If the immediate parent compound contains a single nested
            // compound block (an inner '{ ... }'), replace that inner
            // compound's source range so we don't leave stray braces.
            SourceRange replaceRange = TopLoop->getSourceRange();
            auto parents0 = Result.Context->getParents(*TopLoop);
            if (!parents0.empty()) {
                if (const CompoundStmt *CS = parents0[0].get<CompoundStmt>()) {
                    // If compound has exactly one statement and that statement
                    // is itself a CompoundStmt (extra braces), replace inner one.
                    if (CS->size() == 1) {
                        const Stmt *only = *(CS->body_begin());
                        if (const CompoundStmt *inner = dyn_cast<CompoundStmt>(only)) {
                            // Avoid replacing the function body itself: if this inner
                            // compound is the function's body, fall back to replacing
                            // the loop range to preserve the function prologue/braces.
                            if (FD && FD->getBody() && dyn_cast<CompoundStmt>(FD->getBody()) == inner) {
                                replaceRange = TopLoop->getSourceRange();
                            } else {
                                replaceRange = inner->getSourceRange();
                            }
                        } else {
                            // Otherwise, if the compound contains only loops/compound,
                            // replace the compound to cover any surrounding braces
                            bool onlyLoops = true;
                            for (const Stmt *S : CS->body()) {
                                if (!isa<ForStmt>(S) && !isa<CompoundStmt>(S)) { onlyLoops = false; break; }
                            }
                            if (onlyLoops) {
                                // If this compound is the actual function body, don't
                                // replace it wholesale — that can remove the opening
                                // brace or function prologue. Instead, replace the
                                // original loop range.
                                if (FD && FD->getBody() && dyn_cast<CompoundStmt>(FD->getBody()) == CS) {
                                    replaceRange = TopLoop->getSourceRange();
                                } else {
                                    replaceRange = CS->getSourceRange();
                                }
                            }
                        }
                    }
                }
            }

            if (!TheRewriter.ReplaceText(replaceRange, rvvCode)) {
                ProcessedLocs.insert(StartLoc.getRawEncoding());
            }
        }
    }

private:
    bool shouldSkipFunction(const FunctionDecl *FD) {
        if (!FD) return true;
        auto it = SkipFunctionCache.find(FD);
        if (it != SkipFunctionCache.end()) {
            return it->second;
        }
        bool skip = shouldSkipFunctionByName(FD->getNameAsString());
        SkipFunctionCache.emplace(FD, skip);
        return skip;
    }

    struct FunctionMeta {
        bool valid = false;
        std::map<std::string, std::vector<std::string>> arrayDims;
        std::vector<std::string> scalars;
        std::map<std::string, std::string> arrayDataTypes;
    };

    const FunctionMeta &getFunctionMeta(const FunctionDecl *FD) {
        auto it = FunctionCache.find(FD);
        if (it != FunctionCache.end()) {
            return it->second;
        }

        FunctionMeta meta;
        if (FD) {
            meta.arrayDims = getArrayDimensions(FD, TheRewriter);
            meta.scalars = computeScalarParams(FD, meta.arrayDims);
            meta.arrayDataTypes = getArrayDataTypes(FD, TheRewriter);
            for (const auto& kv : meta.arrayDataTypes) {
            }
            meta.valid = true;
        }

        auto inserted = FunctionCache.emplace(FD, std::move(meta));
        return inserted.first->second;
    }

    Rewriter &TheRewriter;
    ASTAnalyzer analyzer;
    PatternDetector detector;
    std::set<unsigned> ProcessedLocs;
    std::unordered_map<const FunctionDecl *, FunctionMeta> FunctionCache;
    std::unordered_map<const FunctionDecl *, bool> SkipFunctionCache;
};

class FunctionSignatureRewriter : public MatchFinder::MatchCallback {
public:
    FunctionSignatureRewriter(Rewriter &R) : TheRewriter(R) {}

    void run(const MatchFinder::MatchResult &Result) override {
        const FunctionDecl *FD = Result.Nodes.getNodeAs<FunctionDecl>("allFunc");
        if (!FD) return;

        // Skip functions that are explicitly handled by special transformers
        std::string funcName = FD->getNameAsString();
        if (funcName.find("node__.*Softmax") != std::string::npos ||
            funcName.find("node__.*Concat") != std::string::npos ||
            funcName.find("node__.*Split") != std::string::npos ||
            funcName.find("node__.*bilinear") != std::string::npos) {
            return;
        }

        // Get array dimensions and scalars
        ASTAnalyzer analyzer(TheRewriter);
        auto arrayDims = getArrayDimensions(FD, TheRewriter);
        auto scalars = analyzer.extractScalarParams(FD);

        // Rewrite function signatures for scalar parameters
        for (const auto *Param : FD->parameters()) {
            std::string paramName = Param->getNameAsString();
            QualType QT = Param->getType();

            // Auto-inject `restrict` for pointer/array arguments to resolve aliasing limitations
            if (QT->isPointerType() || QT->isArrayType()) {
                std::string typeStr = QT.getAsString();
                if (typeStr.find("restrict") == std::string::npos && typeStr.find("float *") != std::string::npos) {
                    if (typeStr.find("const") != std::string::npos) TheRewriter.ReplaceText(Param->getSourceRange(), "const float * restrict " + paramName); else TheRewriter.ReplaceText(Param->getSourceRange(), "float * restrict " + paramName);
                } else if (typeStr.find("restrict") == std::string::npos && typeStr.find("int *") != std::string::npos) {
                    if (typeStr.find("const") != std::string::npos) TheRewriter.ReplaceText(Param->getSourceRange(), "const int * restrict " + paramName); else TheRewriter.ReplaceText(Param->getSourceRange(), "int * restrict " + paramName);
                }
            }

            if (std::find(scalars.begin(), scalars.end(), paramName) != scalars.end()) {
                // Check if it's a float array or pointer with size 1
                QualType QT = Param->getType();
                bool isFloatArrayOrPointer = false;
                if (QT->isArrayType()) {
                    const ArrayType *AT = QT->getAsArrayTypeUnsafe();
                    if (AT && AT->getElementType()->isFloatingType()) {
                        if (const ConstantArrayType *CAT = dyn_cast<ConstantArrayType>(AT)) {
                            llvm::APInt size = CAT->getSize();
                            if (size == 1) {
                                isFloatArrayOrPointer = true;
                            }
                        }
                    }
                } else if (QT->isPointerType() && QT->getPointeeType()->isFloatingType()) {
                    auto it = arrayDims.find(paramName);
                    if (it != arrayDims.end() && it->second.size() == 1 && it->second[0] == "1") {
                        isFloatArrayOrPointer = true;
                    }
                }
                if (isFloatArrayOrPointer) {
                    // Get the source text of the parameter
                    SourceRange ParamRange = Param->getSourceRange();
                    std::string paramText = getSourceText(ParamRange, TheRewriter.getSourceMgr(), TheRewriter.getLangOpts());
                    // Replace [1] with nothing
                    size_t bracketPos = paramText.find("[1]");
                    if (bracketPos != std::string::npos) {
                        paramText.erase(bracketPos, 3);
                        // TheRewriter.ReplaceText(ParamRange, paramText);
                    }
                }
            }
        }
    }

private:
    Rewriter &TheRewriter;
};

RVVTransformer::RVVTransformer(clang::Rewriter &R) : TheRewriter(R) {
    // Create transformers once in constructor
    CoreTransformer = std::make_unique<Transformer>(TheRewriter);
    SoftmaxRewriter = std::make_unique<SoftmaxFunctionTransformer>(TheRewriter);
    ConcatRewriter = std::make_unique<ConcatFunctionTransformer>(TheRewriter);
    SplitRewriter = std::make_unique<SplitFunctionTransformer>(TheRewriter);
    SigmoidRewriter = std::make_unique<SigmoidFunctionTransformer>(TheRewriter);
    SignatureRewriter = std::make_unique<FunctionSignatureRewriter>(TheRewriter);
}

std::unique_ptr<clang::ASTConsumer> RVVTransformer::createASTConsumer() {
    auto unsupportedFunctions = anyOf(
        matchesName("node_.*Softmax"),
        matchesName("node_.*Concat.*"),
        matchesName("node_.*Split.*"),
        matchesName("node_.*bilinear.*"),
        matchesName("node_.*Gather.*"),
        matchesName("node_.*Scatter.*"),
        matchesName("node_.*Squeeze.*"),
        matchesName("node_.*Unsqueeze.*")
    );

    // Create matchers
    StatementMatcher LoopMatcher = forStmt(
        unless(hasDescendant(forStmt())),
        hasAncestor(functionDecl(unless(unsupportedFunctions)))
    ).bind("innermostLoop");

    DeclarationMatcher SoftmaxMatcher = functionDecl(
        matchesName(".*[sS]oftmax.*")
    ).bind("softmaxFunc");

    DeclarationMatcher ConcatMatcher = functionDecl(
        matchesName("node__.*Concat")
    ).bind("concatFunc");

    DeclarationMatcher SplitMatcher = functionDecl(
        matchesName("node__.*Split")
    ).bind("splitFunc");

    // Add matchers to finder (transformers already created in constructor)
    Finder.addMatcher(LoopMatcher, CoreTransformer.get());
    
    // Auto-inject __restrict__ for functions lacking it
    DeclarationMatcher AllFuncMatcher = functionDecl(
        isDefinition()
    ).bind("allFunc");
    Finder.addMatcher(AllFuncMatcher, SignatureRewriter.get());
    if (CodegenConfig::softmaxEnabled()) {
        Finder.addMatcher(SoftmaxMatcher, SoftmaxRewriter.get());
    }
    if (CodegenConfig::concatEnabled()) {
        Finder.addMatcher(ConcatMatcher, ConcatRewriter.get());
    }
    if (CodegenConfig::splitEnabled()) {
        Finder.addMatcher(SplitMatcher, SplitRewriter.get());
    }

    return Finder.newASTConsumer();
}
