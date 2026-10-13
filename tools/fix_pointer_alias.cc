#include "clang/AST/AST.h"
#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/ASTMatchers/ASTMatchers.h"
#include "clang/Frontend/FrontendActions.h"
#include "clang/Tooling/CommonOptionsParser.h"
#include "clang/Tooling/Tooling.h"
#include "clang/Rewrite/Core/Rewriter.h"
#include "llvm/Support/CommandLine.h"
#include <iostream>

using namespace clang;
using namespace clang::ast_matchers;
using namespace clang::tooling;

auto PointerArgMatcher = functionDecl(hasAnyParameter(hasType(pointerType()))).bind("func");

class RestrictInjector : public MatchFinder::MatchCallback {
public:
    Rewriter &R;
    RestrictInjector(Rewriter &R) : R(R) {}

    void run(const MatchFinder::MatchResult &Result) override {
        const FunctionDecl *FD = Result.Nodes.getNodeAs<FunctionDecl>("func");
        if (!FD) return;

        for (unsigned i = 0; i < FD->getNumParams(); ++i) {
            const ParmVarDecl *PVD = FD->getParamDecl(i);
            if (PVD->getType()->isPointerType() && !PVD->getType().isRestrictQualified()) {
                SourceLocation EndLoc = PVD->getTypeSpecEndLoc();
                // Add restrict
                R.InsertTextAfterToken(EndLoc, " restrict");
            }
        }
    }
};
