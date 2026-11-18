#include "generators/core/sve_generator.h"
#include <regex>
#include <stdexcept>

namespace {
std::string pg(const std::string &bits, const std::string &vl) {
    return "svwhilelt_b" + bits + "_u64((uint64_t)0, (uint64_t)(" + vl + "))";
}
std::string typeSuffix(std::string tag) {
    const size_t m = tag.find('m');
    tag = tag.substr(0, m);
    if (tag[0] == 'i') tag[0] = 's';
    return tag;
}
std::string lowerCall(const std::string &name, const std::vector<std::string> &a) {
    auto arg = [&](size_t i) -> const std::string & {
        if (i >= a.size()) throw std::runtime_error("Invalid intrinsic arguments: " + name);
        return a[i];
    };
    std::smatch match;
    static const std::regex setvl("__riscv_vsetvl(max)?_e(8|16|32|64)m[f]?[1248]");
    if (std::regex_match(name, match, setvl)) {
        const std::string bits = match[2];
        const std::string lanes = bits == "8" ? "svcntb()" : bits == "16" ? "svcnth()" : bits == "64" ? "svcntd()" : "svcntw()";
        return match[1].matched ? lanes : "svcntp_b" + bits + "(svptrue_b" + bits + "(), " + pg(bits, arg(0)) + ")";
    }
    static const std::regex math("rvv_([a-z0-9]+)_(f(?:16|32|64))m[f]?[1248]");
    if (std::regex_match(name, match, math))
        return "sve_" + match[1].str() + "_" + match[2].str() + "(" + arg(0) + ", " + arg(1) + ")";

    static const std::regex tag("[fiu](?:8|16|32|64)m[f]?[1248]");
    std::vector<std::string> types;
    for (auto it = std::sregex_iterator(name.begin(), name.end(), tag); it != std::sregex_iterator(); ++it)
        types.push_back(typeSuffix(it->str()));
    const std::string suffix = types.empty() ? "s" + CodegenConfig::sew() : types.front();
    const std::string bits = suffix.substr(1);
    const std::string vl = a.empty() ? "0" : a.back();
    const std::string pred = pg(bits, vl);
    const auto starts = [&](const std::string &s) { return name.rfind("__riscv_" + s, 0) == 0; };
    if (starts("vreinterpret_v_")) {
        if (types.size() != 2) throw std::runtime_error("Invalid reinterpret: " + name);
        return "svreinterpret_" + types[1] + "_" + types[0] + "(" + arg(0) + ")";
    }
    if (starts("vmand_mm_")) return "svand_b_z(" + pred + ", " + arg(0) + ", " + arg(1) + ")";
    if (starts("vfmv_f_s_")) return "svlastb_" + suffix + "(" + pg(bits, "1") + ", " + arg(0) + ")";
    if (starts("vfmv_v_f_") || starts("vmv_v_x_")) return "svdup_n_" + suffix + "(" + arg(0) + ")";
    if (starts("vid_v_")) return "svindex_" + suffix + "(0, 1)";
    if (starts("vfredmax_")) return "c2sve_reduce_max_" + suffix + "(" + arg(0) + ", " + arg(1) + ", " + arg(2) + ")";
    if (starts("vfredusum_") || starts("vfredosum_"))
        return "svdup_n_" + suffix + "(svlastb_" + suffix + "(" + pg(bits, "1") + ", " + arg(1) + ") + svaddv_" + suffix + "(" + pred + ", " + arg(0) + "))";
    if (starts("vfmacc_vf_"))
        return "svmla_n_" + suffix + "_m(" + pred + ", " + arg(0) + ", " + arg(2) + ", " + arg(1) + ")";
    if (starts("vfneg_v_")) return "svneg_" + suffix + "_x(" + pred + ", " + arg(0) + ")";
    if (starts("vfrdiv_vf_"))
        return "svdiv_" + suffix + "_x(" + pred + ", svdup_n_" + suffix + "(" + arg(1) + "), " + arg(0) + ")";
    for (const std::string cmp : {"lt", "gt", "ge", "le", "eq", "ne"})
        if (starts("vms" + cmp + "_vx_"))
            return "svcmp" + cmp + "_n_" + suffix + "(" + pred + ", " + arg(0) + ", " + arg(1) + ")";
    for (const std::string op : {"add", "sub", "mul", "div", "max", "min"}) {
        if (starts("vf" + op + "_") || starts("v" + op + "_")) {
            const bool scalar = name.find("_vf_") != std::string::npos || name.find("_vx_") != std::string::npos;
            const std::string nativeOp = (suffix[0] == 'f' && (op == "max" || op == "min")) ? op + "nm" : op;
            return "sv" + nativeOp + (scalar ? "_n_" : "_") + suffix + "_x(" + pred + ", " + arg(0) + ", " + arg(1) + ")";
        }
    }
    if (starts("vluxei")) return "c2sve_gather_" + suffix + "(" + arg(0) + ", " + arg(1) + ", " + arg(2) + ")";
    if (starts("vsuxei")) return "c2sve_scatter_" + suffix + "(" + arg(0) + ", " + arg(1) + ", " + arg(2) + ", " + arg(3) + ")";
    if (starts("vlse")) {
        if (bits == "32" || bits == "64") {
            const bool masked = name.size() >= 2 && name.substr(name.size() - 2) == "_m";
            const std::string active = masked ? "svand_b_z(" + pred + ", " + arg(0) + ", " + arg(0) + ")" : pred;
            return "svld1_gather_s" + bits + "offset_" + suffix + "(" + active + ", " + arg(masked ? 1 : 0) + ", svindex_s" + bits + "(0, " + arg(masked ? 2 : 1) + "))";
        }
        if (name.size() >= 2 && name.substr(name.size() - 2) == "_m")
            return "c2sve_load_masked_strided_" + suffix + "(" + arg(0) + ", " + arg(1) + ", " + arg(2) + ", " + arg(3) + ")";
        return "c2sve_load_strided_" + suffix + "(" + arg(0) + ", " + arg(1) + ", " + arg(2) + ")";
    }
    if (starts("vsse")) {
        if (bits == "32" || bits == "64")
            return "svst1_scatter_s" + bits + "offset_" + suffix + "(" + pred + ", " + arg(0) + ", svindex_s" + bits + "(0, " + arg(1) + "), " + arg(2) + ")";
        return "c2sve_store_strided_" + suffix + "(" + arg(0) + ", " + arg(1) + ", " + arg(2) + ", " + arg(3) + ")";
    }
    if (starts("vle")) {
        if (name.size() >= 2 && name.substr(name.size() - 2) == "_m")
            return "svld1_" + suffix + "(svand_b_z(" + pred + ", " + arg(0) + ", " + arg(0) + "), " + arg(1) + ")";
        return "svld1_" + suffix + "(" + pred + ", " + arg(0) + ")";
    }
    if (starts("vse")) return "svst1_" + suffix + "(" + pred + ", " + arg(0) + ", " + arg(1) + ")";
    throw std::runtime_error("SVE lowering is missing for " + name);
}

// Token-aware scanner: strings/comments are copied verbatim; only known
// intrinsic identifiers are rewritten. Arguments are parsed with balanced
// delimiters and recursively lowered, including nested mask expressions.
std::string lower(const std::string &s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size();) {
        if (s.compare(i, 2, "//") == 0 || s.compare(i, 2, "/*") == 0) {
            bool line = s[i + 1] == '/';
            size_t end = s.find(line ? "\n" : "*/", i + 2);
            end = end == std::string::npos ? s.size() : end + (line ? 0 : 2);
            out.append(s, i, end - i); i = end; continue;
        }
        if (s[i] == '"' || s[i] == '\'') {
            size_t end = i + 1;
            while (end < s.size()) {
                if (s[end] == '\\') { end += 2; continue; }
                if (s[end++] == s[i]) break;
            }
            out.append(s, i, end - i); i = end; continue;
        }
        if (!std::isalpha(static_cast<unsigned char>(s[i])) && s[i] != '_') { out += s[i++]; continue; }
        size_t end = i + 1;
        while (end < s.size() && (std::isalnum(static_cast<unsigned char>(s[end])) || s[end] == '_')) ++end;
        std::string token = s.substr(i, end - i);
        if (token == "__riscv_vector") { out += "__ARM_FEATURE_SVE"; i = end; continue; }
        if (token == "C2RVV_CONST_F16_PTR") token = "C2SVE_CONST_F16_PTR";
        if (token == "C2RVV_F16_PTR") token = "C2SVE_F16_PTR";
        std::smatch match;
        static const std::regex vectorType("v(float|int|uint)(8|16|32|64)m[f]?[1248]_t");
        static const std::regex maskType("vbool[0-9]+_t");
        const bool legacyVector = token.rfind("vfloat", 0) == 0 || token.rfind("vint", 0) == 0 || token.rfind("vuint", 0) == 0;
        if (legacyVector && std::regex_match(token, match, vectorType)) token = "sv" + match[1].str() + match[2].str() + "_t";
        else if (token.rfind("vbool", 0) == 0 && std::regex_match(token, maskType)) token = "svbool_t";
        static const std::regex legacyMath("rvv_[a-z0-9]+_f(?:16|32|64)m[f]?[1248]");
        const bool intrinsic = token.rfind("__riscv_", 0) == 0 ||
            (token.rfind("rvv_", 0) == 0 && std::regex_match(token, legacyMath));
        size_t open = end;
        while (open < s.size() && std::isspace(static_cast<unsigned char>(s[open]))) ++open;
        if (!intrinsic || open == s.size() || s[open] != '(') { out += token; i = end; continue; }
        size_t start = open + 1, cursor = start;
        int depth = 1;
        std::vector<std::string> args;
        for (; cursor < s.size() && depth; ++cursor) {
            char c = s[cursor];
            if (c == '(' || c == '[' || c == '{') ++depth;
            else if (c == ')' || c == ']' || c == '}') --depth;
            if ((c == ',' && depth == 1) || depth == 0) {
                if (cursor != start) args.push_back(lower(s.substr(start, cursor - start)));
                start = cursor + 1;
            }
        }
        if (depth) throw std::runtime_error("Unbalanced intrinsic call: " + token);
        out += lowerCall(token, args);
        i = cursor;
    }
    return out;
}
} // namespace

std::string SVEGenerator::lowerLegacyCode(const std::string &code) {
    return lower(code);
}
