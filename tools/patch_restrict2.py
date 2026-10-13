import re

file_path = 'include/core/rvv_transformer.h'
with open(file_path, 'r') as f:
    content = f.read()

target = "std::unique_ptr<clang::ast_matchers::MatchFinder::MatchCallback> SigmoidRewriter;"
replacement = """std::unique_ptr<clang::ast_matchers::MatchFinder::MatchCallback> SigmoidRewriter;
    std::unique_ptr<clang::ast_matchers::MatchFinder::MatchCallback> SignatureRewriter;"""

new_content = content.replace(target, replacement)
with open(file_path, 'w') as f:
    f.write(new_content)


file_path2 = 'src/core/rvv_transformer.cc'
with open(file_path2, 'r') as f:
    content2 = f.read()

target2 = "SigmoidRewriter = std::make_unique<SigmoidFunctionTransformer>(TheRewriter);"
replacement2 = """SigmoidRewriter = std::make_unique<SigmoidFunctionTransformer>(TheRewriter);
    SignatureRewriter = std::make_unique<FunctionSignatureRewriter>(TheRewriter);"""

new_content2 = content2.replace(target2, replacement2)


target3 = """    // Add matchers to finder (transformers already created in constructor)
    Finder.addMatcher(LoopMatcher, CoreTransformer.get());"""
replacement3 = """    // Add matchers to finder (transformers already created in constructor)
    Finder.addMatcher(LoopMatcher, CoreTransformer.get());
    
    // Auto-inject __restrict__ for functions lacking it
    DeclarationMatcher AllFuncMatcher = functionDecl(
        isDefinition()
    ).bind("allFunc");
    Finder.addMatcher(AllFuncMatcher, SignatureRewriter.get());"""

new_content2 = new_content2.replace(target3, replacement3)

with open(file_path2, 'w') as f:
    f.write(new_content2)

print("Patch applied successfully!")
