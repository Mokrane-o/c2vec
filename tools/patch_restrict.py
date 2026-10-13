import re

file_path = 'src/core/rvv_transformer.cc'
with open(file_path, 'r') as f:
    content = f.read()

# Find the loop over parameters in FunctionSignatureRewriter
target = """        for (const auto *Param : FD->parameters()) {
            std::string paramName = Param->getNameAsString();
            if (std::find(scalars.begin(), scalars.end(), paramName) != scalars.end()) {"""

replacement = """        for (const auto *Param : FD->parameters()) {
            std::string paramName = Param->getNameAsString();
            QualType QT = Param->getType();

            // Auto-inject `restrict` for pointer/array arguments to resolve aliasing limitations
            if (QT->isPointerType() || QT->isArrayType()) {
                std::string typeStr = QT.getAsString();
                if (typeStr.find("restrict") == std::string::npos && typeStr.find("float *") != std::string::npos) {
                    TheRewriter.ReplaceText(Param->getSourceRange(), "float * restrict " + paramName);
                } else if (typeStr.find("restrict") == std::string::npos && typeStr.find("int *") != std::string::npos) {
                    TheRewriter.ReplaceText(Param->getSourceRange(), "int * restrict " + paramName);
                }
            }

            if (std::find(scalars.begin(), scalars.end(), paramName) != scalars.end()) {"""

new_content = content.replace(target, replacement)
if new_content != content:
    with open(file_path, 'w') as f:
        f.write(new_content)
    print("Restricted pointers patch applied!")
else:
    print("Patch failed to apply.")
