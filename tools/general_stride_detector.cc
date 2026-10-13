#include "clang/AST/AST.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/Frontend/FrontendActions.h"
#include "clang/Tooling/CommonOptionsParser.h"
#include "clang/Tooling/Tooling.h"
#include "llvm/Support/CommandLine.h"
#include <iostream>

using namespace clang;
using namespace clang::ast_matchers;
using namespace clang::tooling;
using namespace llvm;

// Define a matcher for any For loop that contains an array subscript assignment
auto VectorizableLoopMatcher = forStmt(
    hasBody(hasDescendant(
        binaryOperator(
            hasOperatorName("="),
            hasLHS(arraySubscriptExpr().bind("lhsArray")),
            hasRHS(expr().bind("rhsExpr"))
        ).bind("assignment")
    ))
).bind("vectorizableLoop");

class LoopStrideAnalyzer : public MatchFinder::MatchCallback {
public:
    virtual void run(const MatchFinder::MatchResult &Result) {
        if (const ForStmt *FS = Result.Nodes.getNodeAs<ForStmt>("vectorizableLoop")) {
            const ArraySubscriptExpr *LHS = Result.Nodes.getNodeAs<ArraySubscriptExpr>("lhsArray");
            if (!LHS) return;

            // Extract the loop variable
            const VarDecl *LoopVar = nullptr;
            if (const DeclStmt *InitStmt = dyn_cast<DeclStmt>(FS->getInit())) {
                if (InitStmt->isSingleDecl()) {
                    LoopVar = dyn_cast<VarDecl>(InitStmt->getSingleDecl());
                }
            } else if (const BinaryOperator *InitOp = dyn_cast<BinaryOperator>(FS->getInit())) {
                if (const DeclRefExpr *DRE = dyn_cast<DeclRefExpr>(InitOp->getLHS())) {
                    LoopVar = dyn_cast<VarDecl>(DRE->getDecl());
                }
            }

            if (!LoopVar) return;
            std::string loopVarName = LoopVar->getNameAsString();

            // Analyze array indices
            bool isContiguous = false;
            const Expr *Idx = LHS->getIdx()->IgnoreParenImpCasts();
            if (const DeclRefExpr *IdxRef = dyn_cast<DeclRefExpr>(Idx)) {
                if (IdxRef->getDecl() == LoopVar) {
                    isContiguous = true;
                }
            }

            SourceManager &SM = *Result.SourceManager;
            std::cout << "Detected Loop at line: " << SM.getSpellingLineNumber(FS->getBeginLoc()) << "\n";
            std::cout << "  - Loop Variable: " << loopVarName << "\n";
            std::cout << "  - Memory Access on LHS: " << (isContiguous ? "Contiguous (Stride-1) -> VECTORIZABLE" : "Non-contiguous (Gather/Scatter required)") << "\n";
            std::cout << "--------------------------------------\n";
        }
    }
};

static cl::OptionCategory MyToolCategory("my-tool options");

int main(int argc, const char **argv) {
    auto ExpectedParser = CommonOptionsParser::create(argc, argv, MyToolCategory);
    if (!ExpectedParser) {
        llvm::errs() << ExpectedParser.takeError();
        return 1;
    }
    CommonOptionsParser& OptionsParser = ExpectedParser.get();
    ClangTool Tool(OptionsParser.getCompilations(), OptionsParser.getSourcePathList());

    LoopStrideAnalyzer Analyzer;
    MatchFinder Finder;
    Finder.addMatcher(VectorizableLoopMatcher, &Analyzer);

    return Tool.run(newFrontendActionFactory(&Finder).get());
}
