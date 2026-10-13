#include "utils/ast_analyzer.h"
#include "visitors/visitors.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Lex/Lexer.h"
#include <algorithm>
#include <set>

using namespace clang;

std::vector<std::string> ASTAnalyzer::extractFunctionDeclarations(const FunctionDecl *FD) {
    std::vector<std::string> declarations;
    const SourceManager &SM = TheRewriter.getSourceMgr();
    const LangOptions &LangOpts = FD->getASTContext().getLangOpts();

    if (!FD->hasBody()) return declarations;

    // Get all parameter names to avoid capturing parameter redeclarations
    std::set<std::string> paramNames;
    for (const auto *Param : FD->parameters()) {
        paramNames.insert(Param->getNameAsString());
    }

    // Traverse the function body to find variable declarations that are NOT inside loops
    // and don't depend on loop variables
    DeclarationVisitor visitor(declarations, paramNames, SM, LangOpts);
    visitor.TraverseStmt(FD->getBody());

    return declarations;
}

std::vector<std::string> ASTAnalyzer::extractScalarParams(const FunctionDecl *FD) {
    auto arrayDims = getArrayDimensions(FD, TheRewriter);
    std::vector<std::string> scalars;
    for (const auto *Param : FD->parameters()) {
        QualType QT = Param->getType();
        std::string paramName = Param->getNameAsString();
        
        // Check for floating point scalars
        if (QT->isFloatingType()) {
             scalars.push_back(paramName);
        }
        // Check for integer scalars
        else if (QT->isIntegerType()) {
             scalars.push_back(paramName);
        }
        // Check for small floating point arrays that are likely scalars (e.g., float arr[1])
        else if (QT->isArrayType()) {
            const ArrayType *AT = QT->getAsArrayTypeUnsafe();
            if (AT && AT->getElementType()->isFloatingType()) {
                // Check if it's a small array (size 1) - likely a scalar
                if (const ConstantArrayType *CAT = dyn_cast<ConstantArrayType>(AT)) {
                    llvm::APInt size = CAT->getSize();
                    if (size == 1) {
                        scalars.push_back(paramName);
                    }
                }
            }
        }
        // Check for pointers to float that represent 1-element arrays (scalars)
        else if (QT->isPointerType() && QT->getPointeeType()->isFloatingType()) {
            auto it = arrayDims.find(paramName);
            if (it != arrayDims.end() && it->second.size() == 1 && it->second[0] == "1") {
                scalars.push_back(paramName);
            }
        }
    }
    return scalars;
}