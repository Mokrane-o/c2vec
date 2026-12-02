#include "core/output_handler.h"
#include "utils/codegen_config.h"
#ifdef C2VEC_TARGET_SVE
#include "generators/core/sve_generator.h"
#endif
#include "clang/Rewrite/Core/Rewriter.h"
#include "clang/Frontend/CompilerInstance.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/FileSystem.h"
#include <iostream>
#include <fstream>
#include <string>
#include <vector>
#include <map>
#include <cctype>
#include <regex>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <utility>

extern llvm::cl::opt<std::string> OutputFile;
extern llvm::cl::opt<std::string> OutputFolder;

namespace {

void replaceAllLiteral(std::string &s, const std::string &from, const std::string &to) {
    if (from.empty()) return;
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, from.size(), to);
        pos += to.size();
    }
}

bool parseNumericDefine(const std::string &line, std::string &name, std::string &value) {
    size_t i = 0;
    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size() || line[i] != '#') return false;
    ++i;

    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    static const std::string kDefine = "define";
    if (i + kDefine.size() > line.size() || line.compare(i, kDefine.size(), kDefine) != 0) return false;
    i += kDefine.size();

    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size() || !(std::isalpha(static_cast<unsigned char>(line[i])) || line[i] == '_')) return false;
    size_t nameStart = i;
    ++i;
    while (i < line.size() && (std::isalnum(static_cast<unsigned char>(line[i])) || line[i] == '_')) ++i;
    name.assign(line, nameStart, i - nameStart);

    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    if (i >= line.size() || !std::isdigit(static_cast<unsigned char>(line[i]))) return false;
    size_t valueStart = i;
    ++i;
    while (i < line.size() && std::isdigit(static_cast<unsigned char>(line[i]))) ++i;
    value.assign(line, valueStart, i - valueStart);

    while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) ++i;
    // Allow trailing comments (// ...) or end of line
    return (i == line.size()) || (i + 1 < line.size() && line[i] == '/' && line[i + 1] == '/');
}

void collectNumericDefines(const std::string &content, std::map<std::string, std::string> &defineMap) {
    size_t pos = 0;
    while (pos < content.size()) {
        size_t end = content.find('\n', pos);
        std::string line;
        if (end == std::string::npos) {
            line = content.substr(pos);
            pos = content.size();
        } else {
            line = content.substr(pos, end - pos);
            pos = end + 1;
        }

        std::string name, value;
        if (parseNumericDefine(line, name, value)) {
            defineMap[name] = value;
        }
    }
}

void removeNumericDefineLines(std::string &content) {
    std::string out;
    out.reserve(content.size());

    size_t pos = 0;
    while (pos < content.size()) {
        size_t end = content.find('\n', pos);
        bool hasNewline = (end != std::string::npos);
        size_t lineEnd = hasNewline ? end : content.size();
        std::string line = content.substr(pos, lineEnd - pos);

        std::string name, value;
        if (!parseNumericDefine(line, name, value)) {
            out.append(line);
            if (hasNewline) out.push_back('\n');
        }

        pos = hasNewline ? end + 1 : content.size();
    }

    content.swap(out);
}

void applySEWScalarTypeFix(std::string &content, const std::string &sew) {
    std::string scalarType = (sew == "64") ? "double" : ((sew == "16") ? "_Float16" : "float");
    if (scalarType == "float") {
        return;
    }

    std::regex scalarDeclRegex(R"(\b(?:const\s+)?float\b(?=\s+[A-Za-z_][A-Za-z0-9_]*\s*(?:\[[^\]]*\])?(?:\s*(?:=|,|;|\)|\]))))");
    content = std::regex_replace(content, scalarDeclRegex, scalarType);

    std::regex scalarPtrRegex(R"(\bfloat\b\s+\*(?:\s*restrict)?\s*(?=[A-Za-z_]))");
    content = std::regex_replace(content, scalarPtrRegex, scalarType + " *");

    std::regex scalarArrayRegex(R"(\bfloat\b(?=\s+[A-Za-z_][A-Za-z0-9_]*\s*\[[^\]]*\]))");
    content = std::regex_replace(content, scalarArrayRegex, scalarType);

    std::regex constCastRegex(R"(\(const\s+float\s*\*\))");
    content = std::regex_replace(content, constCastRegex, "(const " + scalarType + " *)");

    std::regex castRegex(R"(\((?:\s*)float\s*\*\))");
    content = std::regex_replace(content, castRegex, "(" + scalarType + " *)");

    std::regex floatSizeofRegex(R"(sizeof\s*\(\s*float\s*\))");
    content = std::regex_replace(content, floatSizeofRegex, "sizeof(" + scalarType + ")");
}

struct FloatEntryParam {
    std::string name;
    std::vector<std::string> dimensions;
    bool isConst;
};

std::string preserveFloatEntryAbiForFp16(std::string &content) {
    const std::regex entryRegex(R"(\bvoid\s+entry\s*\(([^)]*)\)\s*\{)");
    std::smatch entryMatch;
    if (!std::regex_search(content, entryMatch, entryRegex)) {
        return {};
    }

    const std::string paramText = entryMatch[1].str();
    std::vector<std::string> declarations;
    size_t start = 0;
    int bracketDepth = 0;
    for (size_t i = 0; i <= paramText.size(); ++i) {
        if (i < paramText.size() && paramText[i] == '[') ++bracketDepth;
        if (i < paramText.size() && paramText[i] == ']') --bracketDepth;
        if (i == paramText.size() || (paramText[i] == ',' && bracketDepth == 0)) {
            declarations.push_back(paramText.substr(start, i - start));
            start = i + 1;
        }
    }

    if (paramText.find("float") == std::string::npos) {
        return {};
    }

    const std::regex arrayParamRegex(
        R"(^\s*(const\s+)?float\s+([A-Za-z_][A-Za-z0-9_]*)((?:\s*\[\s*[^\]]+\s*\])+)\s*$)");
    const std::regex dimensionRegex(R"(\[\s*([^\]]+?)\s*\])");
    std::vector<FloatEntryParam> params;
    bool hasInput = false;
    bool hasOutput = false;

    for (const auto &declaration : declarations) {
        std::smatch paramMatch;
        if (!std::regex_match(declaration, paramMatch, arrayParamRegex)) {
            throw std::runtime_error(
                "FP16 conversion cannot preserve the float entry ABI for non-fixed-size float parameters");
        }

        FloatEntryParam param;
        param.name = paramMatch[2].str();
        param.isConst = paramMatch[1].matched;
        for (std::sregex_iterator it(paramMatch[3].first, paramMatch[3].second, dimensionRegex), end; it != end; ++it) {
            param.dimensions.push_back((*it)[1].str());
        }
        if (param.dimensions.empty()) {
            throw std::runtime_error("FP16 conversion requires fixed-size entry tensor dimensions");
        }
        hasInput |= param.isConst;
        hasOutput |= !param.isConst;
        params.push_back(std::move(param));
    }

    if (!hasInput || !hasOutput) {
        throw std::runtime_error("FP16 float entry ABI requires at least one input and one output tensor");
    }

    content.replace(
        static_cast<size_t>(entryMatch.position()),
        static_cast<size_t>(entryMatch.length()),
        "static void c2rvv_entry_fp16(" + paramText + ") {");

    std::ostringstream wrapper;
    wrapper << "\nvoid entry(" << paramText << ") {\n";
    for (size_t i = 0; i < params.size(); ++i) {
        const auto &param = params[i];
        wrapper << "    const size_t c2rvv_count_" << i << " = ";
        for (size_t dim = 0; dim < param.dimensions.size(); ++dim) {
            if (dim != 0) wrapper << " * ";
            wrapper << "(size_t)(" << param.dimensions[dim] << ")";
        }
        wrapper << ";\n";
        wrapper << "    _Float16 *c2rvv_buffer_" << i
                << " = (_Float16 *)malloc(c2rvv_count_" << i << " * sizeof(_Float16));\n";
    }
    wrapper << "    if (";
    for (size_t i = 0; i < params.size(); ++i) {
        if (i != 0) wrapper << " || ";
        wrapper << "c2rvv_buffer_" << i << " == NULL";
    }
    wrapper << ") {\n"
            << "        fprintf(stderr, \"c2rvv: unable to allocate FP16 entry buffers\\n\");\n";
    for (size_t i = 0; i < params.size(); ++i) {
        wrapper << "        free(c2rvv_buffer_" << i << ");\n";
    }
    wrapper << "        return;\n"
            << "    }\n";

    for (size_t i = 0; i < params.size(); ++i) {
        if (!params[i].isConst) continue;
        wrapper << "    {\n"
                << "        const float *c2rvv_src_" << i << " = (const float *)" << params[i].name << ";\n"
                << "        for (size_t i = 0; i < c2rvv_count_" << i << "; ++i) {\n"
                << "            c2rvv_buffer_" << i << "[i] = (_Float16)c2rvv_src_" << i << "[i];\n"
                << "        }\n"
                << "    }\n";
    }

    wrapper << "    c2rvv_entry_fp16(";
    for (size_t i = 0; i < params.size(); ++i) {
        if (i != 0) wrapper << ", ";
        const auto &param = params[i];
        wrapper << "(";
        if (param.isConst) wrapper << "const ";
        wrapper << "_Float16 ";
        if (param.dimensions.size() == 1) {
            wrapper << "*";
        } else {
            wrapper << "(*)";
            for (size_t dim = 1; dim < param.dimensions.size(); ++dim) {
                wrapper << "[" << param.dimensions[dim] << "]";
            }
        }
        wrapper << ")c2rvv_buffer_" << i;
    }
    wrapper << ");\n";

    for (size_t i = 0; i < params.size(); ++i) {
        if (params[i].isConst) continue;
        wrapper << "    {\n"
                << "        float *c2rvv_dst_" << i << " = (float *)" << params[i].name << ";\n"
                << "        for (size_t i = 0; i < c2rvv_count_" << i << "; ++i) {\n"
                << "            c2rvv_dst_" << i << "[i] = (float)c2rvv_buffer_" << i << "[i];\n"
                << "        }\n"
                << "    }\n";
    }
    for (size_t i = 0; i < params.size(); ++i) {
        wrapper << "    free(c2rvv_buffer_" << i << ");\n";
    }
    wrapper << "}\n";
    return wrapper.str();
}

} // namespace

std::string processAndFormatOutput(clang::Rewriter &TheRewriter, clang::CompilerInstance &CI) {
    clang::SourceManager &SM = TheRewriter.getSourceMgr();
    clang::FileID MainFileID = SM.getMainFileID();
    const clang::RewriteBuffer *RewriteBuf = TheRewriter.getRewriteBufferFor(MainFileID);

    std::string Content;
    if (RewriteBuf) {
        Content = std::string(RewriteBuf->begin(), RewriteBuf->end());
    } else {
        bool Invalid = false;
        Content = SM.getBufferData(MainFileID, &Invalid).str();
    }

    // --- 1. EXTRACT AND PRESERVE #DEFINES ---
    std::map<std::string, std::string> defineMap;
    if (Content.find("#define") != std::string::npos) {
        collectNumericDefines(Content, defineMap);
    }
    std::string Defines;
    for (const auto& p : defineMap) {
        Defines += "#define " + p.first + " " + p.second + "\n";
    }

    // --- 2. REMOVE OLD ONNX2C HEADER AND INCLUDES ---
    // This removes everything from the start of the file until the first 'union' or 'FUNC_PREFIX void' or 'void node_' or 'static const'
    size_t pos = Content.find("static const");
    size_t pos_union = Content.find("union tensor_union");
    size_t pos_func = Content.find("FUNC_PREFIX void");
    size_t pos_static = Content.find("static inline void");
    size_t pos_node = Content.find("void node_");

    if (pos == std::string::npos || (pos_union != std::string::npos && pos_union < pos)) pos = pos_union;
    if (pos == std::string::npos || (pos_func != std::string::npos && pos_func < pos)) pos = pos_func;
    if (pos == std::string::npos || (pos_static != std::string::npos && pos_static < pos)) pos = pos_static;
    if (pos == std::string::npos || (pos_node != std::string::npos && pos_node < pos)) pos = pos_node;

    if (pos != std::string::npos) {
        Content = Content.substr(pos);
    }

    // --- 2. REPLACE FUNC_PREFIX WITH STATIC INLINE ---
    if (Content.find("FUNC_PREFIX") != std::string::npos) {
        replaceAllLiteral(Content, "FUNC_PREFIX", "static inline");
    }

    // --- 2. REMOVE REDUNDANT LOOP VARIABLE PRE-DECLARATIONS ---
    // Remove legacy declarations like "unsigned i0, i1, i2, i3;" that appear right
    // before generated for-loops. Keep initialized declarations because many generators
    // intentionally emit loop-carried constants/state (e.g. __m_full, in_h_o, kernel_h).
    if (Content.find("for") != std::string::npos) {
        size_t pos = 0;
        while ((pos = Content.find("\n", pos)) != std::string::npos) {
            size_t nextPos = Content.find("\n", pos + 1);
            if (nextPos == std::string::npos) break;
            std::string line = Content.substr(pos + 1, nextPos - pos - 1);
            std::string trimmed = line;
            size_t first = trimmed.find_first_not_of(" \t\r");
            if (first == std::string::npos) {
                pos = nextPos;
                continue;
            }
            size_t last = trimmed.find_last_not_of(" \t\r");
            trimmed = trimmed.substr(first, last - first + 1);

            // Match the beginning of a declaration. SVE calls contain casts
            // such as (uint64_t), which must not make a store look like an
            // unused integer declaration immediately before another loop.
            const bool looksIntDecl =
                trimmed.rfind("signed ", 0) == 0 || trimmed.rfind("unsigned ", 0) == 0 ||
                trimmed.rfind("int ", 0) == 0 || trimmed.rfind("int32_t ", 0) == 0 ||
                trimmed.rfind("uint32_t ", 0) == 0;
            const bool endsWithSemi = !trimmed.empty() && trimmed.back() == ';';
            const bool hasInitializer = trimmed.find('=') != std::string::npos;
            const bool isConstDecl = trimmed.find("const ") != std::string::npos;
            const bool isMultiDecl = trimmed.find(',') != std::string::npos;

            if (looksIntDecl && endsWithSemi && !hasInitializer && !isConstDecl && isMultiDecl) {
                size_t forPos = Content.substr(nextPos + 1).find("for (");
                if (forPos != std::string::npos && forPos < 50) {
                    Content.erase(pos + 1, nextPos - pos);
                    continue;
                }
            }
            pos = nextPos;
        }
    }

    // --- 3. FIX INVALID BROADCAST INDEXING ---
    if (Content.find("idx_rvv") != std::string::npos && (Content.find("tensor_alpha[") != std::string::npos || Content.find("tensor_beta[") != std::string::npos)) {
        auto fix_bc = [&](const std::string& target) {
            size_t pos = 0;
            while ((pos = Content.find(target, pos)) != std::string::npos) {
                size_t end_bracket = Content.find("[idx_rvv]", pos);
                if (end_bracket != std::string::npos && end_bracket < pos + 100) {
                    int bracket_count = 0;
                    for (size_t i = pos; i < end_bracket; ++i) if (Content[i] == '[') bracket_count++;
                    if (bracket_count == 3) {
                        Content.replace(pos + target.length(), end_bracket + 9 - (pos + target.length()), "[0]");
                        pos += target.length() + 3;
                        continue;
                    }
                }
                pos += target.length();
            }
        };
        fix_bc("tensor_alpha[");
        fix_bc("tensor_beta[");
    }

#ifdef C2VEC_TARGET_SVE
    std::string CleanHeader =
        "// Produced by c2sve-transformer\n"
        "// Target Architecture: Arm SVE (vector-length independent)\n"
        "#include <float.h>\n#include <math.h>\n#include <stdbool.h>\n"
        "#include <stdint.h>\n#include <stddef.h>\n#include <string.h>\n"
        "#include <stdlib.h>\n#include <stdio.h>\n#include <arm_sve.h>\n"
        "#define MAX(X,Y) ( X > Y ? X : Y)\n"
        "#define MIN(X,Y) ( X < Y ? X : Y)\n"
        "#define CLIP(X,L) ( MAX(MIN(X,L), -L) )\n\n";
#else
    // --- 3. HEADER GENERATION ---
    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&now_c), "%d.%m.%Y %H:%M:%S");

    // Always include rvv_math.h for RVV code generation - provides macros and helper functions
    std::string mathInclude = "#include \"rvv_math.h\"\n\n";

    const std::string sew = CodegenConfig::sew();
    const std::string lmul = CodegenConfig::lmul(); // e.g. m1, m2, m4, m8
    const std::string fsuf = "f" + sew + lmul;
    const std::string isuf = "i" + sew + lmul;
    const std::string usuf = "u" + sew + lmul;
    const std::string vfloat_t = "vfloat" + sew + lmul + "_t";
    const std::string vint_t = "vint" + sew + lmul + "_t";
    const std::string vuint_t = "vuint" + sew + lmul + "_t";

    int sewBits = 32;
    try {
        sewBits = std::stoi(sew);
    } catch (...) {
        sewBits = 32;
    }
    int lmulInt = CodegenConfig::getLMUL();
    if (lmulInt < 1) lmulInt = 1;
    int maskBits = sewBits / lmulInt;
    if (maskBits < 1) maskBits = 1;
    if (maskBits > 64) maskBits = 64;
    const std::string mbits = std::to_string(maskBits);
    const std::string vbool_t = "vbool" + mbits + "_t";

    std::ostringstream compat;
    compat << "// GCC 12 RVV compatibility aliases (K230 toolchain)\n";
    compat << "#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ < 13)\n";
    
    // Automatically detect all __riscv_ intrinsics/types in the generated Content and alias them.
    // This scales across all functions (gemm, matmul, conv, maxpool, etc.).
    {
        std::set<std::string> riscv_items;
        size_t pos = 0;
        const std::string prefix = "__riscv_";
        while ((pos = Content.find(prefix, pos)) != std::string::npos) {
            size_t start = pos + prefix.length();
            size_t end = start;
            while (end < Content.length() && (isalnum(Content[end]) || Content[end] == '_')) {
                end++;
            }
            if (end > start) {
                riscv_items.insert(Content.substr(start, end - start));
            }
            pos = end;
        }
        
        // Always include these basic types just in case
        riscv_items.insert(vfloat_t);
        riscv_items.insert(vint_t);
        riscv_items.insert(vuint_t);
        riscv_items.insert(vbool_t);

        for (const auto& item : riscv_items) {
            std::string item_str = item;
            if (item_str.find("vle") == 0 && item_str.find("_m") != std::string::npos && item_str.find("_v_") != std::string::npos) {
                // e.g. vle32_v_f32m1_m or vle16_v_f16m2_m
                size_t v_pos = item_str.find("_v_");
                size_t m_pos = item_str.rfind("_m");
                std::string m_suffix = item_str.substr(v_pos + 3, m_pos - (v_pos + 3)); // From vle32_v_f32m1_m get f32m1
                std::string init_val = "0";
                if (m_suffix[0] == 'f') {
                    init_val = (m_suffix.find("f64") == 0) ? "0.0" : "0.0f";
                }
                std::string init_func = (m_suffix[0] == 'f') ? "vfmv_v_f_" : "vmv_v_x_";
                compat << "#ifndef __riscv_" << item << "\n";
                compat << "#define __riscv_" << item << "(mask, base, vl) " << item << "(mask, " << init_func << m_suffix << "(" << init_val << ", vl), base, vl)\n";
                compat << "#endif\n";
            } else if (item_str.find("vlse") == 0 && item_str.find("_m") != std::string::npos && item_str.find("_v_") != std::string::npos) {
                // e.g. vlse32_v_f32m1_m
                size_t v_pos = item_str.find("_v_");
                size_t m_pos = item_str.rfind("_m");
                std::string m_suffix = item_str.substr(v_pos + 3, m_pos - (v_pos + 3));
                std::string init_val = "0";
                if (m_suffix[0] == 'f') {
                    init_val = (m_suffix.find("f64") == 0) ? "0.0" : "0.0f";
                }
                std::string init_func = (m_suffix[0] == 'f') ? "vfmv_v_f_" : "vmv_v_x_";
                compat << "#ifndef __riscv_" << item << "\n";
                compat << "#define __riscv_" << item << "(mask, base, stride, vl) " << item << "(mask, " << init_func << m_suffix << "(" << init_val << ", vl), base, stride, vl)\n";
                compat << "#endif\n";
            } else if (item_str.find("vfredmax_vs_") == 0 || item_str.find("vfredusum_vs_") == 0 || item_str.find("vfredsum_vs_") == 0) {
                compat << "#ifndef __riscv_" << item << "\n";
                compat << "#define __riscv_" << item << "(vec, scalar, vl) " << item << "(scalar, vec, scalar, vl)\n";
                compat << "#endif\n";
            } else {
                compat << "#ifndef __riscv_" << item << "\n";
                compat << "#define __riscv_" << item << " " << item << "\n";
                compat << "#endif\n";
            }
        }
    }
    compat << "#endif\n\n";
    std::string gcc12Compat = compat.str();

    std::string CleanHeader =
        "// Produced by c2rvv-transformer\n"
        "// Generated on: " + ss.str() + "\n"
        "// Target Architecture: RISC-V Vector (RVV) SEW " + CodegenConfig::sew() + " and LMUL " + std::to_string(CodegenConfig::getLMUL()) + "\n"
        "// ------------------------------------------------------------\n"
        "#include <float.h>\n"
        "#include <math.h>\n"
        "#include <stdbool.h>\n"
        "#include <stdint.h>\n"
        "#include <string.h>\n"
        "#include <stddef.h>\n"
        "#include <stdlib.h>\n"
        "#include <stdio.h>\n"
        "#if defined(__riscv) || defined(__riscv_vector)\n#include <riscv_vector.h>\n#endif\n"
        "#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 13)\n"
        "typedef _Float16 __fp16;\n"
        "#endif\n"
        "#ifndef C2RVV_CONST_F16_PTR\n"
        "#define C2RVV_CONST_F16_PTR(p) ((const __fp16*)(p))\n"
        "#endif\n"
        "#ifndef C2RVV_F16_PTR\n"
        "#define C2RVV_F16_PTR(p) ((__fp16*)(p))\n"
        "#endif\n\n" +
        gcc12Compat +
        mathInclude +
        "#define MAX(X,Y) ( X > Y ? X : Y)\n"
        "#define MIN(X,Y) ( X < Y ? X : Y)\n"
        "#define CLIP(X,L) ( MAX(MIN(X,L), -L) )\n\n"
        "// RVV Optimized Math Helpers\n"
        "// rvv_exp_f32m1 from rvv_math.h is used for sigmoid vectorization\n\n";

#endif

    // Add extracted #defines for dimensions (D0, D1, M, K, N, etc.)
    if (!Defines.empty()) {
        CleanHeader += Defines + "\n";
    }

    // --- 4. REMOVE REMAINING #DEFINES FROM CONTENT ---
    if (Content.find("#define") != std::string::npos) {
        removeNumericDefineLines(Content);
    }

    // --- 4b. REMOVE DUPLICATE STANDARD INCLUDES FROM CONTENT ---
    // Keep canonical includes only in CleanHeader above.
    // Use fast string::find instead of multiline regex — regex on 100MB+ content is extremely slow.
    {
        static const std::vector<std::string> stdIncludes = {
            "#include <float.h>",
            "#include <math.h>",
            "#include <stdbool.h>",
            "#include <stdint.h>",
            "#include <string.h>",
            "#include <stddef.h>",
            "#include <stdlib.h>",
            "#include <stdio.h>",
            "#if defined(__riscv) || defined(__riscv_vector)\n#include <riscv_vector.h>\n#endif",
        };
        auto removeIncludeLine = [](std::string& s, const std::string& inc) {
            size_t pos = 0;
            while ((pos = s.find(inc, pos)) != std::string::npos) {
                size_t lineStart = (pos > 0) ? s.rfind('\n', pos - 1) + 1 : 0;
                bool onlyWS = true;
                for (size_t i = lineStart; i < pos; ++i)
                    if (!isspace((unsigned char)s[i])) { onlyWS = false; break; }
                if (!onlyWS) { pos += inc.size(); continue; }
                size_t lineEnd = s.find('\n', pos);
                lineEnd = (lineEnd != std::string::npos) ? lineEnd + 1 : s.size();
                s.erase(lineStart, lineEnd - lineStart);
            }
        };
        for (const auto& inc : stdIncludes)
            removeIncludeLine(Content, inc);
    }

    // --- 5. VECTORIZE SIMPLE SCALAR SIGMOID LOOPS ---
    // Replace simple per-element sigmoid loops like:
    // for (int i = 0; i < N; i++) { ((float*)y)[i] = sigmoid(((float*)x)[i]); }
    // with an RVV loop that calls the generated rvv_sigmoid function.
    // This post-pass rewrites loops with explicit (float*) casts and f32 RVV helpers,
    // so keep it strictly SEW32 to avoid corrupting FP64/FP16 buffers.
    if (CodegenConfig::sew() == "32" &&
        (CodegenConfig::sigmoidEnabled() || CodegenConfig::siluEnabled() || CodegenConfig::elementwiseEnabled()) &&
        Content.find("sigmoid(") != std::string::npos && Content.find("for") != std::string::npos) {
    try {
        std::string sew = CodegenConfig::sew();
        std::string lmul = std::to_string(CodegenConfig::getLMUL());
        std::string vsetvl = "vsetvl_e" + sew + "m" + lmul;
        std::string load_fn = "vle" + sew + "_v_f" + sew + "m" + lmul;
        std::string store_fn = "vse" + sew + "_v_f" + sew + "m" + lmul;
        std::string float_vec = "vfloat" + sew + "m" + lmul + "_t";
        std::string rvv_sigmoid = "rvv_sigmoid_f" + sew + "m" + lmul;

        // Regex to catch the canonical generated sigmoid loop pattern
        size_t pos = 0;
        while ((pos = Content.find("for (int ", pos)) != std::string::npos) {
            size_t sig_pos = Content.find("= sigmoid(((float*)", pos);
            if (sig_pos != std::string::npos && sig_pos < pos + 200) {
                size_t semi1 = Content.find(";", pos);
                size_t semi2 = Content.find(";", semi1 + 1);
                if (semi1 != std::string::npos && semi2 != std::string::npos) {
                    std::string idx_var = Content.substr(pos + 9, Content.find("=", pos) - (pos + 9));
                    idx_var.erase(0, idx_var.find_first_not_of(" \t")); idx_var.erase(idx_var.find_last_not_of(" \t") + 1);
                    size_t lt_pos = Content.find("<", semi1);
                    if (lt_pos != std::string::npos && lt_pos < semi2) {
                        std::string limit = Content.substr(lt_pos + 1, semi2 - (lt_pos + 1));
                        limit.erase(0, limit.find_first_not_of(" \t")); limit.erase(limit.find_last_not_of(" \t") + 1);
                        size_t assign_pos = Content.find("=", semi2);
                        if (assign_pos != std::string::npos && assign_pos < sig_pos) {
                            size_t cast1 = Content.rfind("(float*)", assign_pos);
                            size_t p_close1 = Content.find(")", cast1);
                            std::string outptr = Content.substr(p_close1 + 1, Content.find(")", p_close1 + 1) - (p_close1 + 1));
                            outptr.erase(0, outptr.find_first_not_of(" \t")); outptr.erase(outptr.find_last_not_of(" \t") + 1);
                            size_t cast2 = Content.find("(float*)", sig_pos);
                            size_t p_close2 = Content.find(")", cast2);
                            std::string inptr = Content.substr(p_close2 + 1, Content.find(")", p_close2 + 1) - (p_close2 + 1));
                            inptr.erase(0, inptr.find_first_not_of(" \t")); inptr.erase(inptr.find_last_not_of(" \t") + 1);
                            size_t loop_end = Content.find("}", sig_pos);
                            if (loop_end != std::string::npos) {
                                std::string repl = "{\n";
                                repl += "    size_t n = " + limit + ";\n";
                                repl += "    for (size_t i_rvv = 0; i_rvv < n; ) {\n";
                                repl += "        size_t vl = " + vsetvl + "(n - i_rvv);\n";
                                repl += "        " + float_vec + " v_x = " + load_fn + "(((float*)" + inptr + ") + i_rvv, vl);\n";
                                repl += "        " + float_vec + " v_res = " + rvv_sigmoid + "(v_x, vl);\n";
                                repl += "        " + store_fn + "(((float*)" + outptr + ") + i_rvv, v_res, vl);\n";
                                repl += "        i_rvv += vl;\n";
                                repl += "    }\n";
                                repl += "}";
                                Content.replace(pos, loop_end - pos + 1, repl);
                                pos += repl.length();
                                continue;
                            }
                        }
                    }
                }
            }
            pos += 5;
        }
    } catch (...) {
        // If anything goes wrong, fall back to original content
    }
    }

    std::string fp16EntryWrapper;
#ifndef C2VEC_TARGET_SVE
    if (CodegenConfig::sew() == "16") {
        fp16EntryWrapper = preserveFloatEntryAbiForFp16(Content);
    }
#endif
    applySEWScalarTypeFix(Content, CodegenConfig::sew());
    Content += fp16EntryWrapper;
    std::string FinalContent = CleanHeader + Content;

#ifdef C2VEC_TARGET_SVE
    std::string sveCode = SVEGenerator::lowerLegacyCode(FinalContent);
    // Pure arithmetic kernels need only ACLE. Add runtime support only when
    // the emitted code actually calls a helper or needs an FP16 pointer macro.
    static const std::regex supportCall(
        R"(\b(c2sve_[A-Za-z0-9_]+|sve_[a-z0-9]+_f(16|32|64)|C2SVE_(CONST_)?F16_PTR)\s*\()");
    if (std::regex_search(sveCode, supportCall))
        sveCode = "#include \"sve_math.h\"\n" + sveCode;
    return sveCode;
#else
    return FinalContent;
#endif
}

bool writeOutputToFile(const std::string& content, const std::string& outputPath) {
    std::ofstream OutFile(outputPath);
    if (!OutFile) {
        llvm::errs() << "Error opening output file: " << outputPath << "\n";
        return false;
    }

    OutFile << content;
    OutFile.close();

    if (!OutFile) {
        llvm::errs() << "Error writing to file " << outputPath << "\n";
        return false;
    }

    return true;
}
