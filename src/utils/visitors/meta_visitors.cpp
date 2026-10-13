#include "visitors.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Lex/Lexer.h"
#include <algorithm>

using namespace clang;

// GlobalArrayVisitor for collecting global array dimensions
GlobalArrayVisitor::GlobalArrayVisitor(std::map<std::string, std::vector<std::string>> &d, const SourceManager &sm, const LangOptions &lo)
    : dims(d), SM(sm), LangOpts(lo) {}

bool GlobalArrayVisitor::VisitVarDecl(VarDecl *VD) {
    if (!VD->isFileVarDecl()) return true; // Only global variables
    std::string name = VD->getNameAsString();
    QualType QT = VD->getType();
    std::vector<std::string> d;
    bool isArrayOrPointer = false;
    while (QT->isArrayType() || QT->isPointerType()) {
        isArrayOrPointer = true;
        if (const ConstantArrayType *CAT = dyn_cast_or_null<ConstantArrayType>(QT.getTypePtr())) {
            d.push_back(std::to_string(CAT->getSize().getZExtValue()));
            QT = CAT->getElementType();
        } else if (const VariableArrayType *VAT = dyn_cast_or_null<VariableArrayType>(QT.getTypePtr())) {
            if (VAT->getSizeExpr()) {
                std::string dim = getSourceText(VAT->getSizeExpr()->getSourceRange(), SM, LangOpts);
                d.push_back(dim);
            } else {
                d.push_back("UNKNOWN");
            }
            QT = VAT->getElementType();
        } else if (QT->isPointerType()) {
             QT = QT->getPointeeType();
        } else { break; }
    }
    if (!d.empty() || isArrayOrPointer) dims[name] = d;
    return true;
}

// GlobalArrayTypeVisitor for collecting global array data types
GlobalArrayTypeVisitor::GlobalArrayTypeVisitor(std::map<std::string, std::string> &dt, 
                                              std::function<std::string(QualType)> func,
                                              const SourceManager &sm, const LangOptions &lo)
    : dataTypes(dt), getBaseTypeStringFunc(func), SM(sm), LangOpts(lo) {}

bool GlobalArrayTypeVisitor::VisitVarDecl(VarDecl *VD) {
    if (!VD->isFileVarDecl()) return true; // Only global variables
    std::string name = VD->getNameAsString();
    QualType QT = VD->getType();
    if (QT->isArrayType() || QT->isPointerType()) {
        dataTypes[name] = getBaseTypeStringFunc(QT);
    }
    return true;
}

// DeclarationVisitor for extracting function declarations
DeclarationVisitor::DeclarationVisitor(std::vector<std::string> &decls, const std::set<std::string> &params,
                                      const SourceManager &sm, const LangOptions &lo)
    : declarations(decls), paramNames(params), SM(sm), LangOpts(lo) {}

bool DeclarationVisitor::TraverseForStmt(ForStmt *FS) {
    bool wasInsideLoop = insideLoop;
    insideLoop = true;
    bool result = RecursiveASTVisitor::TraverseForStmt(FS);
    insideLoop = wasInsideLoop;
    return result;
}

bool DeclarationVisitor::VisitDeclStmt(DeclStmt *DS) {
    // Only capture declarations that are NOT inside loops
    if (insideLoop) return true;

    for (const auto *D : DS->decls()) {
        if (const VarDecl *VD = dyn_cast<VarDecl>(D)) {
            std::string varName = VD->getNameAsString();
            
            // Skip parameters (they're already declared in function signature)
            if (paramNames.count(varName)) continue;
            
            // Skip if this is a local variable declaration inside a loop
            if (!VD->isLocalVarDecl()) continue;

            std::string declText = getSourceText(DS->getSourceRange(), SM, LangOpts);
            if (!declText.empty()) {
                // Strip trailing semicolon if present
                if (declText.back() == ';') declText.pop_back();
                declarations.push_back(declText);
            }
        }
    }
    return true;
}