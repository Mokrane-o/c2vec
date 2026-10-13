#ifndef VISITORS_H
#define VISITORS_H

#include "utils/ast_analyzer.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include <vector>
#include <map>
#include <string>
#include <set>
#include <functional>

namespace clang {
class SourceManager;
class LangOptions;
class ASTContext;
class VarDecl;
class DeclStmt;
class QualType;
class ForStmt;
}

std::string getSourceText(clang::SourceRange Range, const clang::SourceManager &SM, const clang::LangOptions &LangOpts);

// ArrayAccessVisitor for analyzing memory accesses
class ArrayAccessVisitor : public clang::RecursiveASTVisitor<ArrayAccessVisitor> {
public:
    std::vector<LoopPatternAnalysis::MemoryAccess> accesses;
    const clang::SourceManager &SM;
    clang::ASTContext *Context;

    ArrayAccessVisitor(const clang::SourceManager &sm, clang::ASTContext *ctx);

    bool VisitBinaryOperator(clang::BinaryOperator *BO);
    bool VisitCompoundAssignOperator(clang::CompoundAssignOperator *CAO);
    bool TraverseArraySubscriptExpr(clang::ArraySubscriptExpr *ASE);
    bool VisitDeclRefExpr(clang::DeclRefExpr *DRE);
    void analyzeExpression(clang::Expr *E, bool isWrite);
};

// GlobalArrayVisitor for collecting global array dimensions
class GlobalArrayVisitor : public clang::RecursiveASTVisitor<GlobalArrayVisitor> {
public:
    std::map<std::string, std::vector<std::string>> &dims;
    const clang::SourceManager &SM;
    const clang::LangOptions &LangOpts;

    GlobalArrayVisitor(std::map<std::string, std::vector<std::string>> &d, const clang::SourceManager &sm, const clang::LangOptions &lo);
    bool VisitVarDecl(clang::VarDecl *VD);
};

// GlobalArrayTypeVisitor for collecting global array data types
class GlobalArrayTypeVisitor : public clang::RecursiveASTVisitor<GlobalArrayTypeVisitor> {
public:
    std::map<std::string, std::string> &dataTypes;
    std::function<std::string(clang::QualType)> getBaseTypeStringFunc;
    const clang::SourceManager &SM;
    const clang::LangOptions &LangOpts;

    GlobalArrayTypeVisitor(std::map<std::string, std::string> &dt, 
                          std::function<std::string(clang::QualType)> func,
                          const clang::SourceManager &sm, const clang::LangOptions &lo);
    bool VisitVarDecl(clang::VarDecl *VD);
};

// DeclarationVisitor for extracting function declarations
class DeclarationVisitor : public clang::RecursiveASTVisitor<DeclarationVisitor> {
public:
    std::vector<std::string> &declarations;
    const std::set<std::string> &paramNames;
    const clang::SourceManager &SM;
    const clang::LangOptions &LangOpts;
    bool insideLoop = false;

    DeclarationVisitor(std::vector<std::string> &decls, const std::set<std::string> &params,
                      const clang::SourceManager &sm, const clang::LangOptions &lo);
    bool TraverseForStmt(clang::ForStmt *FS);
    bool VisitDeclStmt(clang::DeclStmt *DS);
};

#endif // VISITORS_H