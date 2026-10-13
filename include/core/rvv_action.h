#ifndef RVV_ACTION_H
#define RVV_ACTION_H

#include "clang/Frontend/FrontendActions.h"
#include "clang/Rewrite/Core/Rewriter.h"
#include "core/rvv_transformer.h"
#include <memory>

class Action : public clang::ASTFrontendAction {
public:
    Action();
    void EndSourceFileAction() override;
    std::unique_ptr<clang::ASTConsumer> CreateASTConsumer(clang::CompilerInstance &CI, llvm::StringRef file) override;

private:
    clang::Rewriter TheRewriter;
    RVVTransformer Transformer;
};

#endif // RVV_ACTION_H