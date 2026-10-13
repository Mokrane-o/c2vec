#ifndef AST_ANALYZER_H
#define AST_ANALYZER_H

#include "clang/AST/AST.h"
#include "clang/Rewrite/Core/Rewriter.h"
#include <vector>
#include <string>
#include <map>

using namespace clang;

std::string getSourceText(SourceRange Range, const SourceManager &SM, const LangOptions &LangOpts);

struct LoopPatternAnalysis {
    struct MemoryAccess {
        std::string arrayName;
        std::vector<std::string> indexExpressions;
        bool isWrite;
        // Per-index maps of variable -> coefficient (as string). Example: for index "k * 5 + j",
        // coeffs[0]["k"] = "5", coeffs[0]["j"] = "1".
        std::vector<std::map<std::string, std::string>> indexCoeffs;
    };
    struct LoopInfo {
        std::string var;
        std::string bound;
        std::string init;
        std::string step;
        std::vector<std::string> bodyStatements;
    };
    std::vector<LoopInfo> nest;
    std::vector<std::string> guards; // Boundary checks like if(ii0 < 0)
    long upperBound = 0;
    std::string upperBoundExpr; 
    std::string loopVar;
    std::string assignmentRHS;
    std::vector<MemoryAccess> memoryAccesses;
};

class ASTAnalyzer {
public:
    ASTAnalyzer(Rewriter &R);
    // Updated signature to include ASTContext
    LoopPatternAnalysis analyzeLoopPrimitives(const ForStmt *FS, ASTContext &Ctx);
    std::vector<std::string> extractScalarParams(const FunctionDecl *FD);
    // New method to extract all variable declarations in the function
    std::vector<std::string> extractFunctionDeclarations(const FunctionDecl *FD);

private:
    Rewriter &TheRewriter;
};

// Standalone utility functions (moved from ASTAnalyzer)
std::map<std::string, std::vector<std::string>> getArrayDimensions(const FunctionDecl *FD, Rewriter &R);
std::map<std::string, std::string> getArrayDataTypes(const FunctionDecl *FD, Rewriter &R);

#endif