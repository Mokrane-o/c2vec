import sys

with open("src/core/rvv_action.cc", "r") as f:
    content = f.read()

repl = """
    std::string FinalCode = processAndFormatOutput(TheRewriter, getCompilerInstance());
    if (FinalCode.find("_Float16") != std::string::npos) {
        FinalCode = "#define C2RVV_MODEL_IS_FP16 1\\n" + FinalCode;
    }
"""

content = content.replace("std::string FinalCode = processAndFormatOutput(TheRewriter, getCompilerInstance());", repl)

with open("src/core/rvv_action.cc", "w") as f:
    f.write(content)
