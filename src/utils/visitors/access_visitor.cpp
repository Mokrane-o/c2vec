#include "visitors.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/ASTContext.h"
#include "clang/AST/ParentMapContext.h"
#include "clang/Lex/Lexer.h"
#include "clang/AST/Type.h"
#include <algorithm>
#include <map>
#include <sstream>

using namespace clang;

std::string getSourceText(SourceRange Range, const SourceManager &SM, const LangOptions &LangOpts) {
    return Lexer::getSourceText(CharSourceRange::getTokenRange(Range), SM, LangOpts, 0).str();
}

ArrayAccessVisitor::ArrayAccessVisitor(const SourceManager &sm, ASTContext *ctx) : SM(sm), Context(ctx) {}

bool ArrayAccessVisitor::VisitBinaryOperator(BinaryOperator *BO) {
    if (BO && BO->isAssignmentOp() && BO->getLHS()) {
        analyzeExpression(BO->getLHS(), true);
    }
    return true;
}

bool ArrayAccessVisitor::VisitCompoundAssignOperator(CompoundAssignOperator *CAO) {
    if (CAO && CAO->getLHS()) analyzeExpression(CAO->getLHS(), true);
    return true;
}

bool ArrayAccessVisitor::TraverseArraySubscriptExpr(ArraySubscriptExpr *ASE) {
    if (!ASE) return true;
    
    // Check if this ASE is the LHS of an assignment
    bool isLHS = false;
    auto parents = Context->getParents(*ASE);
    if (!parents.empty()) {
        if (const BinaryOperator *BO = parents[0].get<BinaryOperator>()) {
            if (BO->isAssignmentOp() && BO->getLHS() == ASE) isLHS = true;
        }
        if (const CompoundAssignOperator *CAO = parents[0].get<CompoundAssignOperator>()) {
            if (CAO->getLHS() == ASE) isLHS = true;
        }
    }

    if (!isLHS) analyzeExpression(ASE, false);
    
    // Traverse the index to find any other accesses inside it
    if (ASE->getIdx()) TraverseStmt(ASE->getIdx());
    return true;
}

bool ArrayAccessVisitor::VisitDeclRefExpr(DeclRefExpr *DRE) {
    if (!DRE || !Context) return true;
    
    // Skip function references
    if (isa<FunctionDecl>(DRE->getDecl())) return true;

    // Check if this DRE is part of an ArraySubscriptExpr we already handled
    // OR if it's the LHS of an assignment
    bool isInArraySubscript = false;
    auto tempParents = Context->getParents(*DRE);
    while (!tempParents.empty()) {
        const DynTypedNode &p = tempParents[0];
        if (p.get<ArraySubscriptExpr>()) {
            isInArraySubscript = true;
            break;
        }
        if (p.get<ImplicitCastExpr>() || p.get<ParenExpr>()) {
            tempParents = Context->getParents(p);
            continue;
        }
        tempParents = Context->getParents(p);
    }
    if (isInArraySubscript) return true;

    auto parents = Context->getParents(*DRE);
    while (!parents.empty()) {
        const DynTypedNode &parent = parents[0];
        if (const BinaryOperator *BO = parent.get<BinaryOperator>()) {
            if (BO->isAssignmentOp() && BO->getLHS() == DRE) return true;
        }
        if (parent.get<ImplicitCastExpr>() || parent.get<ParenExpr>()) {
            parents = Context->getParents(parent);
            continue;
        }
        break;
    }

    analyzeExpression(DRE, false);
    return true;
}

void ArrayAccessVisitor::analyzeExpression(Expr *E, bool isWrite) {
    if (!E) return;  // Safety check
    
    E = E->IgnoreParenImpCasts();
    Expr *Base = E;
    std::vector<std::string> indices;
    std::vector<std::map<std::string,std::string>> coeffMaps;
    
    while (true) {
        if (auto *ASE = dyn_cast<ArraySubscriptExpr>(Base)) {
            if (!ASE->getIdx()) break;  // Safety check
            Expr *idxExpr = ASE->getIdx()->IgnoreParenImpCasts();
            std::string idxText = getSourceText(idxExpr->getSourceRange(), SM, Context->getLangOpts());
            indices.insert(indices.begin(), idxText);
            // Compute variable coefficients for this index expression
            std::map<std::string,std::string> coeffs;
            auto addCoeff = [&](const std::string& key, long long delta) {
                if (delta == 0) return;
                long long cur = 0;
                auto it = coeffs.find(key);
                if (it != coeffs.end()) {
                    try { cur = std::stoll(it->second); } catch (...) { cur = 0; }
                }
                cur += delta;
                if (cur == 0) coeffs.erase(key);
                else coeffs[key] = std::to_string(cur);
            };

            // Lambda to recursively collect signed linear coeffs
            std::function<void(Expr*, long long)> collect = [&](Expr* ex, long long sign) {
                if (!ex) return;
                ex = ex->IgnoreParenImpCasts();
                if (auto *BO = dyn_cast<BinaryOperator>(ex)) {
                    if (BO->getOpcode() == BO_Mul) {
                        Expr *L = BO->getLHS()->IgnoreParenImpCasts();
                        Expr *R = BO->getRHS()->IgnoreParenImpCasts();
                        if (auto *LDR = dyn_cast<DeclRefExpr>(L)) {
                            if (auto *RDR = dyn_cast<DeclRefExpr>(R)) {
                                std::string lv = LDR->getNameInfo().getName().getAsString();
                                std::string rv = RDR->getNameInfo().getName().getAsString();
                                auto isLikelyLoopVar = [](const std::string& v) {
                                    if (v.empty()) return false;
                                    if (v.size() == 1) return true;
                                    char c = v[0];
                                    return c == 'i' || c == 'j' || c == 'k' || c == 'o' || c == 'w' || c == 'h' || c == 'c' || c == 'r' || c == 'n' || c == 'd';
                                };
                                std::string targetVar = lv;
                                std::string coeffExpr = rv;
                                if (isLikelyLoopVar(rv) && !isLikelyLoopVar(lv)) {
                                    targetVar = rv;
                                    coeffExpr = lv;
                                }
                                if (sign == -1) coeffExpr = "(-1 * " + coeffExpr + ")";
                                coeffs[targetVar] = coeffExpr;
                                return;
                            }
                        }
                        // Handle linear terms: var * const or const * var
                        if (auto *LDR = dyn_cast<DeclRefExpr>(L)) {
                            if (auto *RIL = dyn_cast<IntegerLiteral>(R)) {
                                std::string var = LDR->getNameInfo().getName().getAsString();
                                long long val = static_cast<long long>(RIL->getValue().getSExtValue());
                                addCoeff(var, sign * val);
                                return;
                            }
                        }
                        if (auto *RDR = dyn_cast<DeclRefExpr>(R)) {
                            if (auto *LIL = dyn_cast<IntegerLiteral>(L)) {
                                std::string var = RDR->getNameInfo().getName().getAsString();
                                long long val = static_cast<long long>(LIL->getValue().getSExtValue());
                                addCoeff(var, sign * val);
                                return;
                            }
                        }
                        if (auto *LIL = dyn_cast<IntegerLiteral>(L)) {
                            if (auto *RIL = dyn_cast<IntegerLiteral>(R)) {
                                long long lv = static_cast<long long>(LIL->getValue().getSExtValue());
                                long long rv = static_cast<long long>(RIL->getValue().getSExtValue());
                                addCoeff("", sign * lv * rv);
                                return;
                            }
                        }
                        // Fallback for non-linear products: traverse conservatively
                        collect(BO->getLHS(), sign);
                        collect(BO->getRHS(), sign);
                    } else if (BO->getOpcode() == BO_Add || BO->getOpcode() == BO_Sub) {
                        collect(BO->getLHS(), sign);
                        collect(BO->getRHS(), BO->getOpcode() == BO_Sub ? -sign : sign);
                    } else {
                        collect(BO->getLHS(), sign);
                        collect(BO->getRHS(), sign);
                    }
                } else if (auto *DRE = dyn_cast<DeclRefExpr>(ex)) {
                    std::string var = DRE->getNameInfo().getName().getAsString();
                    addCoeff(var, sign);
                } else if (auto *IL = dyn_cast<IntegerLiteral>(ex)) {
                    addCoeff("", sign * static_cast<long long>(IL->getValue().getSExtValue()));
                } else if (auto *UO = dyn_cast<UnaryOperator>(ex)) {
                    if (UO->getOpcode() == UO_Minus) {
                        collect(UO->getSubExpr(), -sign);
                    } else collect(UO->getSubExpr(), sign);
                } else {
                    // fallback: traverse children
                    for (Stmt *child : ex->children()) {
                        if (auto *ce = dyn_cast_or_null<Expr>(child)) collect(ce, sign);
                    }
                }
            };
            collect(idxExpr, 1);
            coeffMaps.insert(coeffMaps.begin(), coeffs);
            Base = ASE->getBase()->IgnoreParenImpCasts();
            if (!Base) break;  // Safety check
        } else if (auto *UO = dyn_cast<UnaryOperator>(Base)) {
            if (UO->getOpcode() == UO_Deref) {
                Base = UO->getSubExpr()->IgnoreParenImpCasts();
                if (!Base) break;
            } else {
                break;
            }
        } else {
            break;
        }
    }

    if (auto *DRE = dyn_cast<DeclRefExpr>(Base)) {
        std::string name = DRE->getNameInfo().getName().getAsString();
        
        // CLEANUP: Prevent garbage characters from uninitialized memory
        if (name.empty() || (unsigned char)name[0] > 127) return;

        LoopPatternAnalysis::MemoryAccess access;
        access.arrayName = name;
        access.indexExpressions = indices;
        access.indexCoeffs = coeffMaps;
        access.isWrite = isWrite;
        
        bool exists = false;
        for(const auto &a : accesses) {
            if (a.arrayName == access.arrayName && a.isWrite == isWrite && a.indexExpressions == indices) {
                exists = true;
                break;
            }
        }
        if(!exists) accesses.push_back(access);
    }
}