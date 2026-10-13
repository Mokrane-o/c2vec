#include "utils/ast_analyzer.h"
#include "visitors/visitors.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/AST/ASTContext.h"
#include "clang/Lex/Lexer.h"
#include <algorithm>

using namespace clang;

LoopPatternAnalysis ASTAnalyzer::analyzeLoopPrimitives(const ForStmt *FS, ASTContext &Ctx) {
    LoopPatternAnalysis result;
    const SourceManager &SM = TheRewriter.getSourceMgr();
    const LangOptions &LangOpts = Ctx.getLangOpts();

    const ForStmt *CurrentLoop = FS;
    while (CurrentLoop) {
        LoopPatternAnalysis::LoopInfo info;
        
        // 1. Extract Loop Variable(s)
        if (const Stmt *Init = CurrentLoop->getInit()) {
            if (const DeclStmt *DS = dyn_cast<DeclStmt>(Init)) {
                for (const auto *D : DS->decls()) {
                    if (const VarDecl *VD = dyn_cast<VarDecl>(D)) {
                        std::string v = VD->getNameAsString();
                        std::string i = VD->getInit() ? getSourceText(VD->getInit()->getSourceRange(), SM, LangOpts) : "0";
                        if (info.var.empty() || (v.find('i') == 0 && v.length() <= 2)) {
                            if (!info.var.empty()) {
                                info.bodyStatements.push_back("int32_t " + info.var + " = " + info.init);
                            }
                            info.var = v;
                            info.init = i;
                        } else {
                            info.bodyStatements.push_back("int32_t " + v + " = " + i);
                        }
                    }
                }
            } else if (const Expr *E = dyn_cast<Expr>(Init)) {
                // Handle assignment in init, e.g., for (i = 0; ...)
                auto handleExpr = [&](auto& self, const Expr *exp) -> void {
                    if (const BinaryOperator *BO = dyn_cast<BinaryOperator>(exp)) {
                        if (BO->isAssignmentOp()) {
                            if (const DeclRefExpr *DRE = dyn_cast<DeclRefExpr>(BO->getLHS())) {
                                std::string v = DRE->getNameInfo().getName().getAsString();
                                std::string i = BO->getRHS() ? getSourceText(BO->getRHS()->getSourceRange(), SM, LangOpts) : "0";
                                if (info.var.empty()) {
                                    info.var = v;
                                    info.init = i;
                                } else {
                                    info.bodyStatements.push_back("int32_t " + v + " = " + i);
                                }
                            }
                        } else if (BO->getOpcode() == BO_Comma) {
                            self(self, BO->getLHS());
                            self(self, BO->getRHS());
                        }
                    }
                };
                handleExpr(handleExpr, E);
            }
        }

        // 2. Extract Bound
        // Prefer AST extraction (BinaryOperator), but fall back to parsing the condition text
        // to avoid empty bounds when the condition is wrapped in parens/casts.
        if (const Expr *CondExprRaw = CurrentLoop->getCond()) {
            const Expr *CondExpr = CondExprRaw->IgnoreParenImpCasts();
            if (const BinaryOperator *Cond = dyn_cast_or_null<BinaryOperator>(CondExpr)) {
                if (Cond->getRHS()) {
                    info.bound = getSourceText(Cond->getRHS()->getSourceRange(), SM, LangOpts);
                }
            }

            // Fallback: parse textual condition like "i < N" or "i < N && ..."
            if (info.bound.empty() && !info.var.empty()) {
                std::string condText = getSourceText(CondExprRaw->getSourceRange(), SM, LangOpts);
                if (!condText.empty()) {
                    // Find the loop var occurrence, then a comparator, then the bound expression.
                    // Stop at &&, ||, ')', or end.
                    size_t vpos = condText.find(info.var);
                    if (vpos != std::string::npos) {
                        size_t cmpPos = condText.find('<', vpos + info.var.size());
                        size_t cmpLen = 0;
                        if (cmpPos != std::string::npos) {
                            // Handle <= as well
                            cmpLen = (cmpPos + 1 < condText.size() && condText[cmpPos + 1] == '=') ? 2 : 1;
                        } else {
                            cmpPos = condText.find('>', vpos + info.var.size());
                            if (cmpPos != std::string::npos) {
                                cmpLen = (cmpPos + 1 < condText.size() && condText[cmpPos + 1] == '=') ? 2 : 1;
                            }
                        }

                        if (cmpPos != std::string::npos && cmpLen > 0) {
                            std::string rhs = condText.substr(cmpPos + cmpLen);
                            // Trim leading spaces
                            rhs.erase(0, rhs.find_first_not_of(" \t"));
                            // Cut at common delimiters
                            size_t cut = rhs.find("&&");
                            size_t cut2 = rhs.find("||");
                            if (cut == std::string::npos || (cut2 != std::string::npos && cut2 < cut)) cut = cut2;
                            size_t cut3 = rhs.find(')');
                            if (cut == std::string::npos || (cut3 != std::string::npos && cut3 < cut)) cut = cut3;
                            if (cut != std::string::npos) rhs = rhs.substr(0, cut);
                            // Trim trailing spaces
                            rhs.erase(rhs.find_last_not_of(" \t") + 1);
                            if (!rhs.empty()) info.bound = rhs;
                        }
                    }
                }
            }
        }

        // 3. Extract Step
        if (const Expr *Step = CurrentLoop->getInc()) {
            info.step = getSourceText(Step->getSourceRange(), SM, LangOpts);
        }

        result.nest.push_back(info);

        // Move to inner loop if exists
        const Stmt *Body = CurrentLoop->getBody();
        const ForStmt *NextLoop = nullptr;
        
        if (const CompoundStmt *CS = dyn_cast_or_null<CompoundStmt>(Body)) {
            for (const Stmt *S : CS->body()) {
                if (const ForStmt *Inner = dyn_cast_or_null<ForStmt>(S)) {
                    NextLoop = Inner;
                } else if (const IfStmt *IS = dyn_cast_or_null<IfStmt>(S)) {
                    if (IS->getCond()) {
                        result.guards.push_back(getSourceText(IS->getCond()->getSourceRange(), SM, LangOpts));
                    }
                } else if (const BinaryOperator *BO = dyn_cast_or_null<BinaryOperator>(S)) {
                    // Capture assignment as a body statement
                    std::string stmtText = getSourceText(S->getSourceRange(), SM, LangOpts);
                    if (!stmtText.empty()) {
                        if (stmtText.back() == ';') stmtText.pop_back();
                        result.nest.back().bodyStatements.push_back(stmtText);
                    }

                    if (BO->isAssignmentOp() && BO->getRHS()) {
                        std::string rhs = getSourceText(BO->getRHS()->getSourceRange(), SM, LangOpts);
                        rhs.erase(std::remove(rhs.begin(), rhs.end(), ';'), rhs.end());
                        // Always capture the RHS - later assignments in the loop override earlier ones
                        // This ensures we get the main computation (e.g., sigmoid) not intermediate assignments
                        result.assignmentRHS = rhs;
                    }
                } else {
                    // Capture other statements (like variable definitions)
                    std::string stmtText = getSourceText(S->getSourceRange(), SM, LangOpts);
                    if (!stmtText.empty()) {
                        // Strip trailing semicolon if present
                        if (stmtText.back() == ';') stmtText.pop_back();
                        result.nest.back().bodyStatements.push_back(stmtText);
                    }
                }
            }
        } else if (const ForStmt *Inner = dyn_cast_or_null<ForStmt>(Body)) {
            NextLoop = Inner;
        } else if (const BinaryOperator *BO = dyn_cast_or_null<BinaryOperator>(Body)) {
            // Handle single assignment statement as loop body (without braces)
            if (BO->isAssignmentOp() && BO->getRHS()) {
                std::string rhs = getSourceText(BO->getRHS()->getSourceRange(), SM, LangOpts);
                rhs.erase(std::remove(rhs.begin(), rhs.end(), ';'), rhs.end());
                // Always capture the RHS for proper pattern detection
                result.assignmentRHS = rhs;
            }
            std::string stmtText = getSourceText(Body->getSourceRange(), SM, LangOpts);
            if (!stmtText.empty()) {
                if (stmtText.back() == ';') stmtText.pop_back();
                result.nest.back().bodyStatements.push_back(stmtText);
            }
        }

        if (!NextLoop) {
            // We are at the innermost loop
            result.loopVar = info.var;
            result.upperBoundExpr = info.bound;
        }
        CurrentLoop = NextLoop;
    }

    // Final pass for memory accesses across the entire nest
    ArrayAccessVisitor visitor(SM, &Ctx);
    visitor.TraverseStmt(const_cast<ForStmt*>(FS));
    result.memoryAccesses = visitor.accesses;

    return result; 
}