#ifndef RVV_TRANSFORMER_H
#define RVV_TRANSFORMER_H

#include "clang/ASTMatchers/ASTMatchFinder.h"
#include "clang/AST/ASTConsumer.h"
#include "clang/Rewrite/Core/Rewriter.h"
#include <memory>

class RVVTransformer {
public:
    RVVTransformer(clang::Rewriter &R);

    std::unique_ptr<clang::ASTConsumer> createASTConsumer();

private:
    clang::Rewriter &TheRewriter;
    clang::ast_matchers::MatchFinder Finder;
    
    // Store transformers as member variables to prevent dangling pointers
    std::unique_ptr<clang::ast_matchers::MatchFinder::MatchCallback> CoreTransformer;
    std::unique_ptr<clang::ast_matchers::MatchFinder::MatchCallback> SoftmaxRewriter;
    std::unique_ptr<clang::ast_matchers::MatchFinder::MatchCallback> ConcatRewriter;
    std::unique_ptr<clang::ast_matchers::MatchFinder::MatchCallback> SplitRewriter;
    std::unique_ptr<clang::ast_matchers::MatchFinder::MatchCallback> SigmoidRewriter;
    std::unique_ptr<clang::ast_matchers::MatchFinder::MatchCallback> SignatureRewriter;
};

#endif // RVV_TRANSFORMER_H