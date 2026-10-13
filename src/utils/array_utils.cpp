#include "utils/ast_analyzer.h"
#include "visitors/visitors.h"
#include "clang/AST/RecursiveASTVisitor.h"
#include "clang/Lex/Lexer.h"
#include <algorithm>

using namespace clang;

// Global state for array dimensions (moved from ASTAnalyzer)
static std::map<std::string, std::vector<std::string>> globalArrayDims;
static bool globalDimsCollected = false;
static std::map<std::string, std::string> globalArrayDataTypes;
static bool globalDataTypesCollected = false;

std::map<std::string, std::vector<std::string>> getArrayDimensions(const FunctionDecl *FD, Rewriter &R) {
    std::map<std::string, std::vector<std::string>> dims;
    const SourceManager &SM = R.getSourceMgr();
    const LangOptions &LangOpts = R.getLangOpts();

    // Collect global array dimensions only once
    if (!globalDimsCollected) {
        GlobalArrayVisitor visitor(globalArrayDims, SM, LangOpts);
        visitor.TraverseDecl(FD->getASTContext().getTranslationUnitDecl());
        globalDimsCollected = true;
    }

    // Copy global dims
    dims.insert(globalArrayDims.begin(), globalArrayDims.end());

    // Collect parameter dimensions
    for (const auto *Param : FD->parameters()) {
        std::string name = Param->getNameAsString();
        QualType QT = Param->getOriginalType(); 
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
    }
    return dims;
}

std::map<std::string, std::string> getArrayDataTypes(const FunctionDecl *FD, Rewriter &R) {
    std::map<std::string, std::string> dataTypes;
    const SourceManager &SM = R.getSourceMgr();
    const LangOptions &LangOpts = R.getLangOpts();

    // Helper function to get the base type string
    auto getBaseTypeString = [&](QualType QT) -> std::string {
        // Strip array/pointer qualifiers to get the base type
        while (QT->isArrayType() || QT->isPointerType()) {
            if (QT->isArrayType()) {
                QT = QT->getAsArrayTypeUnsafe()->getElementType();
            } else if (QT->isPointerType()) {
                QT = QT->getPointeeType();
            }
        }
        return QT.getAsString();
    };

    // Collect global array data types only once
    if (!globalDataTypesCollected) {
        GlobalArrayTypeVisitor globalVisitor(globalArrayDataTypes, getBaseTypeString, SM, LangOpts);
        globalVisitor.TraverseDecl(FD->getASTContext().getTranslationUnitDecl());
        globalDataTypesCollected = true;
    }

    // Copy cached globals
    dataTypes.insert(globalArrayDataTypes.begin(), globalArrayDataTypes.end());

    // Collect parameter data types
    for (const auto *Param : FD->parameters()) {
        std::string name = Param->getNameAsString();
        QualType QT = Param->getOriginalType();
        if (QT->isArrayType() || QT->isPointerType()) {
            dataTypes[name] = getBaseTypeString(QT);
        }
    }

    return dataTypes;
}