#include <iostream>
#include <string>
#include <cstdlib> // for atoi
#include <chrono>
#include <ctime>
#include <iomanip>
#include <sstream>
#include <set>

int main(int argc, char* argv[]) {
    std::string sew_str = "32"; // default
    std::string lmul_str = "1"; // default
    
    // Parse command line arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--sew" && i + 1 < argc) {
            sew_str = argv[++i];
        } else if (arg == "--lmul" && i + 1 < argc) {
            lmul_str = argv[++i];
        }
    }
    
    int sew = std::atoi(sew_str.c_str());
    int lmul = std::atoi(lmul_str.c_str());

    const std::string sew_token = std::to_string(sew);
    const std::string lmul_token = "m" + std::to_string(lmul);
    const std::string f_suffix = "f" + sew_token + lmul_token;
    const std::string i_suffix = "i" + sew_token + lmul_token;
    const std::string u_suffix = "u" + sew_token + lmul_token;

    int mask_bits = sew / ((lmul > 0) ? lmul : 1);
    if (mask_bits < 1) mask_bits = 1;
    if (mask_bits > 64) mask_bits = 64;
    const std::string b_suffix = "b" + std::to_string(mask_bits);
    
    // IEEE-754 constants
    int bias, mantissa_bits;
    if (sew == 16) {
        bias = 15;
        mantissa_bits = 10;
    } else if (sew == 64) {
        bias = 1023;
        mantissa_bits = 52;
    } else { // 32
        bias = 127;
        mantissa_bits = 23;
    }
    
    // Get current timestamp
    auto now = std::chrono::system_clock::now();
    auto now_time_t = std::chrono::system_clock::to_time_t(now);
    std::stringstream ss;
    ss << std::put_time(std::localtime(&now_time_t), "%d.%m.%Y %H:%M:%S");
    
    std::ostringstream ss_body;
    
    // Output the C header
    ss_body << "// Produced by c2rvv-transformer\n";
    ss_body << "// Generated on: " << ss.str() << "\n";
    ss_body << "// Target Architecture: RISC-V Vector (RVV) SEW " << sew << " and LMUL " << lmul << "\n";
    ss_body << "// ------------------------------------------------------------\n\n";
    ss_body << "#ifndef RVV_MATH_H\n";
    ss_body << "#define RVV_MATH_H\n\n";
    ss_body << "#if defined(__riscv) || defined(__riscv_vector)\n#include <riscv_vector.h>\n#else\n// Mock types for x86 IntelliSense to prevent C/C++(20) errors\ntypedef float  vfloat16m1_t;\ntypedef float  vfloat16m2_t;\ntypedef float  vfloat16m4_t;\ntypedef float  vfloat16m8_t;\ntypedef float  vfloat32m1_t;\ntypedef float  vfloat32m2_t;\ntypedef float  vfloat32m4_t;\ntypedef float  vfloat32m8_t;\ntypedef double vfloat64m1_t;\ntypedef double vfloat64m2_t;\ntypedef double vfloat64m4_t;\ntypedef double vfloat64m8_t;\ntypedef int    vint16m1_t;\ntypedef int    vint16m2_t;\ntypedef int    vint16m4_t;\ntypedef int    vint16m8_t;\ntypedef int    vint32m1_t;\ntypedef int    vint32m2_t;\ntypedef int    vint32m4_t;\ntypedef int    vint32m8_t;\ntypedef long long vint64m1_t;\ntypedef long long vint64m2_t;\ntypedef long long vint64m4_t;\ntypedef long long vint64m8_t;\ntypedef unsigned int vuint16m1_t;\ntypedef unsigned int vuint16m2_t;\ntypedef unsigned int vuint16m4_t;\ntypedef unsigned int vuint16m8_t;\ntypedef unsigned int vuint32m1_t;\ntypedef unsigned int vuint32m2_t;\ntypedef unsigned int vuint32m4_t;\ntypedef unsigned int vuint32m8_t;\ntypedef unsigned long long vuint64m1_t;\ntypedef unsigned long long vuint64m2_t;\ntypedef unsigned long long vuint64m4_t;\ntypedef unsigned long long vuint64m8_t;\ntypedef bool   vbool64_t;\ntypedef bool   vbool32_t;\ntypedef bool   vbool16_t;\ntypedef bool   vbool8_t;\ntypedef bool   vbool4_t;\ntypedef bool   vbool2_t;\ntypedef bool   vbool1_t;\n#endif\n\n";
    ss_body << "#include <math.h>\n";
    ss_body << "#include <stddef.h>\n\n";
    ss_body << "#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 13)\n";
    ss_body << "typedef _Float16 __fp16;\n";
    ss_body << "#endif\n\n";

    ss_body << "// Legacy type aliases\n";
    ss_body << "#define __riscv_vfloat" << sew_token << lmul_token << "_t vfloat" << sew_token << lmul_token << "_t\n";
    if (lmul != 2) {
        ss_body << "#define __riscv_vfloat" << sew_token << "m2_t vfloat" << sew_token << "m2_t\n";
    }
    ss_body << "#define __riscv_vint" << sew_token << lmul_token << "_t   vint" << sew_token << lmul_token << "_t\n";
    ss_body << "#define __riscv_vuint" << sew_token << lmul_token << "_t  vuint" << sew_token << lmul_token << "_t\n";
    ss_body << "#define __riscv_vbool" << mask_bits << "_t    vbool" << mask_bits << "_t\n\n";
    
    // Macros
    ss_body << "// Helper macros for type-generic intrinsics\n";
    ss_body << "#define VFMAX_VF(sew, lmul) __riscv_vfmax_vf_f##sew##m##lmul\n";
    ss_body << "#define VFMIN_VF(sew, lmul) __riscv_vfmin_vf_f##sew##m##lmul\n";
    ss_body << "#define VFADD_VF(sew, lmul) __riscv_vfadd_vf_f##sew##m##lmul\n";
    ss_body << "#define VFMUL_VF(sew, lmul) __riscv_vfmul_vf_f##sew##m##lmul\n";
    ss_body << "#define VFMV_V_F(sew, lmul) __riscv_vfmv_v_f_f##sew##m##lmul\n";
    ss_body << "#define VFNMSSAC_VF(sew, lmul) __riscv_vfnmsac_vf_f##sew##m##lmul\n";
    ss_body << "#define VFMACC_VV(sew, lmul) __riscv_vfmacc_vv_f##sew##m##lmul\n";
    ss_body << "#define VFCVT_X_F_V(sew, lmul) __riscv_vfcvt_x_f_v_i##sew##m##lmul\n";
    ss_body << "#define VFCVT_F_X_V(sew, lmul) __riscv_vfcvt_f_x_v_f##sew##m##lmul\n";
    ss_body << "#define VSLL_VX(sew, lmul) __riscv_vsll_vx_i##sew##m##lmul\n";
    ss_body << "#define VADD_VX(sew, lmul) __riscv_vadd_vx_i##sew##m##lmul\n";
    ss_body << "#define VREINTERPRET_I_TO_F(sew, lmul) __riscv_vreinterpret_v_i##sew##m##lmul##_f##sew##m##lmul\n";
    ss_body << "#define VFMUL_VV(sew, lmul) __riscv_vfmul_vv_f##sew##m##lmul\n";
    ss_body << "#define VFNEG_V(sew, lmul) __riscv_vfneg_v_f##sew##m##lmul\n";
    ss_body << "#define VFADD_VV(sew, lmul) __riscv_vfadd_vv_f##sew##m##lmul\n";
    ss_body << "#define VFSUB_VV(sew, lmul) __riscv_vfsub_vv_f##sew##m##lmul\n";
    ss_body << "#define VFSUB_VF(sew, lmul) __riscv_vfsub_vf_f##sew##m##lmul\n";
    ss_body << "#define VFDIV_VV(sew, lmul) __riscv_vfdiv_vv_f##sew##m##lmul\n\n";    ss_body << "#define VFABS_V(sew, lmul) __riscv_vfabs_v_f##sew##m##lmul\n";
    ss_body << "#define VFSGNJ_VF(sew, lmul) __riscv_vfsgnj_vf_f##sew##m##lmul\n";    

    std::string float_type = "vfloat" + std::to_string(sew) + "m" + std::to_string(lmul) + "_t";
    std::string int_type = "vint" + std::to_string(sew) + "m" + std::to_string(lmul) + "_t";

    const std::string scalar_storage_type = (sew == 64) ? "double" : (sew == 16 ? "__fp16" : "float");
    const std::string scalar_math_type = (sew == 64) ? "double" : "float";
    const std::string spill_intrinsic = "__riscv_vse" + std::to_string(sew) + "_v_f" + std::to_string(sew) + "m" + std::to_string(lmul);
    const std::string reload_intrinsic = "__riscv_vle" + std::to_string(sew) + "_v_f" + std::to_string(sew) + "m" + std::to_string(lmul);

    ss_body << "// Helper for mapping scalar math functions across a vector\n";
    ss_body << "static inline " << float_type << " rvv_apply_unary_f" << sew << "m" << lmul << "(" << float_type << " v_x, size_t vl, "
              << scalar_math_type << " (*scalar_fn)(" << scalar_math_type << ")) {\n";
    ss_body << "    " << scalar_storage_type << " input[vl];\n";
    ss_body << "    " << scalar_storage_type << " output[vl];\n";
    ss_body << "    " << spill_intrinsic << "(input, v_x, vl);\n";
    ss_body << "    for (size_t i = 0; i < vl; ++i) {\n";
    ss_body << "        output[i] = (" << scalar_storage_type << ")scalar_fn((" << scalar_math_type << ")input[i]);\n";
    ss_body << "    }\n";
    ss_body << "    return " << reload_intrinsic << "(output, vl);\n";
    ss_body << "}\n\n";

    auto emitUnaryVectorMath = [&](const std::string& helperName, const std::string& scalarFnName) {
        ss_body << "static inline " << float_type << " " << helperName << "(" << float_type << " v_x, size_t vl) {\n";
        ss_body << "    return rvv_apply_unary_f" << sew << "m" << lmul << "(v_x, vl, " << scalarFnName << ");\n";
        ss_body << "}\n\n";
    };

    auto emitHyperbolicFromExp = [&](const std::string& helperName, const std::string& body) {
        ss_body << "static inline " << float_type << " " << helperName << "(" << float_type << " v_x, size_t vl) {\n";
        ss_body << body;
        ss_body << "}\n\n";
    };
    // Constants
    // For FP16, keep exp clamp in a range that maps cleanly to half exponents
    // when reconstructing 2^k via bit manipulation.
    std::string clamp_min = (sew == 16) ? "-10.0f" : "-88.0f";
    std::string clamp_max = (sew == 16) ? "10.0f" : "88.0f";
    ss_body << "// Activation clamp constants\n";
    ss_body << "#define RVV_ACTIVATION_CLAMP_MIN " << clamp_min << "\n";
    ss_body << "#define RVV_ACTIVATION_CLAMP_MAX " << clamp_max << "\n\n";
    
    // Exp function
    std::string func_name = "rvv_exp_f" + std::to_string(sew) + "m" + std::to_string(lmul);
    
    ss_body << "// Exponential function\n";
    ss_body << "static inline " << float_type << " " << func_name << "(" << float_type << " v_x, size_t vl) {\n";
    ss_body << "    // Clamp input\n";
    ss_body << "    v_x = __riscv_vfmax_vf_f" << sew << "m" << lmul << "(__riscv_vfmin_vf_f" << sew << "m" << lmul << "(v_x, RVV_ACTIVATION_CLAMP_MAX, vl), RVV_ACTIVATION_CLAMP_MIN, vl);\n";
    ss_body << "\n";
    ss_body << "    // k = round(x / ln2) - simple truncation\n";
    ss_body << "    " << float_type << " v_k = __riscv_vfmul_vf_f" << sew << "m" << lmul << "(v_x, 1.44269504f, vl);\n";
    ss_body << "    " << int_type << " v_k_int = __riscv_vfcvt_x_f_v_i" << sew << "m" << lmul << "(v_k, vl);\n";
    ss_body << "    " << float_type << " v_k_f = __riscv_vfcvt_f_x_v_f" << sew << "m" << lmul << "(v_k_int, vl);\n";
    ss_body << "    " << float_type << " v_r = __riscv_vfnmsac_vf_f" << sew << "m" << lmul << "(v_x, 0.69314718f, v_k_f, vl);\n";
    ss_body << "\n";
    ss_body << "    // Horner's Method Polynomial\n";
    ss_body << "    " << float_type << " v_exp = __riscv_vfmv_v_f_f" << sew << "m" << lmul << "(0.00833333f, vl);\n";
    ss_body << "    v_exp = __riscv_vfmul_vv_f" << sew << "m" << lmul << "(v_exp, v_r, vl);\n";
    ss_body << "    v_exp = __riscv_vfadd_vf_f" << sew << "m" << lmul << "(v_exp, 0.04166667f, vl);\n";
    ss_body << "    v_exp = __riscv_vfmul_vv_f" << sew << "m" << lmul << "(v_exp, v_r, vl);\n";
    ss_body << "    v_exp = __riscv_vfadd_vf_f" << sew << "m" << lmul << "(v_exp, 0.16666667f, vl);\n";
    ss_body << "    v_exp = __riscv_vfmul_vv_f" << sew << "m" << lmul << "(v_exp, v_r, vl);\n";
    ss_body << "    v_exp = __riscv_vfadd_vf_f" << sew << "m" << lmul << "(v_exp, 0.50000000f, vl);\n";
    ss_body << "    v_exp = __riscv_vfmul_vv_f" << sew << "m" << lmul << "(v_exp, v_r, vl);\n";
    ss_body << "    v_exp = __riscv_vfadd_vf_f" << sew << "m" << lmul << "(v_exp, 1.00000000f, vl);\n";
    ss_body << "    v_exp = __riscv_vfmul_vv_f" << sew << "m" << lmul << "(v_exp, v_r, vl);\n";
    ss_body << "    v_exp = __riscv_vfadd_vf_f" << sew << "m" << lmul << "(v_exp, 1.00000000f, vl);\n";
    ss_body << "\n";
    ss_body << "    // 2^k\n";
    ss_body << "    " << int_type << " v_ieee_k = __riscv_vsll_vx_i" << sew << "m" << lmul << "(__riscv_vadd_vx_i" << sew << "m" << lmul << "(v_k_int, " << bias << ", vl), " << mantissa_bits << ", vl);\n";
    ss_body << "    " << float_type << " v_2k = __riscv_vreinterpret_v_i" << sew << "m" << lmul << "_f" << sew << "m" << lmul << "(v_ieee_k);\n";
    ss_body << "    return __riscv_vfmul_vv_f" << sew << "m" << lmul << "(v_exp, v_2k, vl);\n";
    ss_body << "}\n\n";

    const std::string unary_suffix = std::to_string(sew) + "m" + std::to_string(lmul);
    const std::string sin_fn = (sew == 64) ? "sin" : "sinf";
    const std::string cos_fn = (sew == 64) ? "cos" : "cosf";
    const std::string tan_fn = (sew == 64) ? "tan" : "tanf";

    emitUnaryVectorMath("rvv_sin_f" + unary_suffix, sin_fn);
    emitUnaryVectorMath("rvv_cos_f" + unary_suffix, cos_fn);
    emitUnaryVectorMath("rvv_tan_f" + unary_suffix, tan_fn);

    {
        std::stringstream body;
        body << "    " << float_type << " v_neg_x = __riscv_vfneg_v_f" << sew << "m" << lmul << "(v_x, vl);\n";
        body << "    " << float_type << " v_exp_x = rvv_exp_f" << sew << "m" << lmul << "(v_x, vl);\n";
        body << "    " << float_type << " v_exp_neg_x = rvv_exp_f" << sew << "m" << lmul << "(v_neg_x, vl);\n";
        body << "    " << float_type << " v_sum = __riscv_vfadd_vv_f" << sew << "m" << lmul << "(v_exp_x, v_exp_neg_x, vl);\n";
        body << "    return __riscv_vfmul_vf_f" << sew << "m" << lmul << "(v_sum, 0.5f, vl);\n";
        emitHyperbolicFromExp("rvv_cosh_f" + unary_suffix, body.str());
    }

    {
        std::stringstream body;
        body << "    " << float_type << " v_neg_x = __riscv_vfneg_v_f" << sew << "m" << lmul << "(v_x, vl);\n";
        body << "    " << float_type << " v_exp_x = rvv_exp_f" << sew << "m" << lmul << "(v_x, vl);\n";
        body << "    " << float_type << " v_exp_neg_x = rvv_exp_f" << sew << "m" << lmul << "(v_neg_x, vl);\n";
        body << "    " << float_type << " v_diff = __riscv_vfsub_vv_f" << sew << "m" << lmul << "(v_exp_x, v_exp_neg_x, vl);\n";
        body << "    return __riscv_vfmul_vf_f" << sew << "m" << lmul << "(v_diff, 0.5f, vl);\n";
        emitHyperbolicFromExp("rvv_sinh_f" + unary_suffix, body.str());
    }

    {
        std::stringstream body;
        body << "    " << float_type << " v_two_x = __riscv_vfmul_vf_f" << sew << "m" << lmul << "(v_x, 2.0f, vl);\n";
        body << "    " << float_type << " v_exp_2x = rvv_exp_f" << sew << "m" << lmul << "(v_two_x, vl);\n";
        body << "    " << float_type << " v_num = __riscv_vfsub_vf_f" << sew << "m" << lmul << "(v_exp_2x, 1.0f, vl);\n";
        body << "    " << float_type << " v_den = __riscv_vfadd_vf_f" << sew << "m" << lmul << "(v_exp_2x, 1.0f, vl);\n";
        body << "    return __riscv_vfdiv_vv_f" << sew << "m" << lmul << "(v_num, v_den, vl);\n";
        emitHyperbolicFromExp("rvv_tanh_f" + unary_suffix, body.str());
    }
    
    // Sigmoid
    std::string sigmoid_name = "rvv_sigmoid_f" + std::to_string(sew) + "m" + std::to_string(lmul);
    ss_body << "// Sigmoid function\n";
    ss_body << "static inline " << float_type << " " << sigmoid_name << "(" << float_type << " v_x, size_t vl) {\n";
    ss_body << "    " << float_type << " v_neg_x = __riscv_vfneg_v_f" << sew << "m" << lmul << "(v_x, vl);\n";
    ss_body << "    " << float_type << " v_exp_neg_x = " << func_name << "(v_neg_x, vl);\n";
    ss_body << "    " << float_type << " v_one = __riscv_vfmv_v_f_f" << sew << "m" << lmul << "(1.0f, vl);\n";
    ss_body << "    " << float_type << " v_one_plus_exp = __riscv_vfadd_vv_f" << sew << "m" << lmul << "(v_one, v_exp_neg_x, vl);\n";
    ss_body << "    return __riscv_vfdiv_vv_f" << sew << "m" << lmul << "(v_one, v_one_plus_exp, vl);\n";
    ss_body << "}\n\n";
    
    // SiLU
    std::string silu_name = "rvv_silu_f" + std::to_string(sew) + "m" + std::to_string(lmul);
    ss_body << "// SiLU function\n";
    ss_body << "static inline " << float_type << " " << silu_name << "(" << float_type << " v_x, size_t vl) {\n";
    ss_body << "    " << float_type << " v_sigmoid = " << sigmoid_name << "(v_x, vl);\n";
    ss_body << "    return __riscv_vfmul_vv_f" << sew << "m" << lmul << "(v_x, v_sigmoid, vl);\n";
    ss_body << "}\n\n";
    
    ss_body << "#endif\n";
    
    std::string content = ss_body.str();
    
    // Automatically detect all __riscv_ prefixed items in the generated file 
    // to provide GCC 12 aliases for the K230 toolchain.
    std::ostringstream compat;
    compat << "// On older GCC RVV toolchains (e.g. GCC 12) that expose only\n";
    compat << "// unprefixed intrinsics, map __riscv_* names to legacy symbols.\n";
    compat << "#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ < 13)\n";
    
    std::set<std::string> riscv_items;
    size_t pos = 0;
    const std::string prefix = "__riscv_";
    while ((pos = content.find(prefix, pos)) != std::string::npos) {
        size_t start = pos + prefix.length();
        size_t end = start;
        // Don't include macro arguments like f##sew##m##lmul in the dynamic shim...
        // For rvv_math_generator we only match actual alpha-numeric chars and _
        while (end < content.length() && (isalnum(content[end]) || content[end] == '_')) {
            end++;
        }
        if (end > start) {
            riscv_items.insert(content.substr(start, end - start));
        }
        pos = end;
    }
    
    for (const auto& item : riscv_items) {
        compat << "#ifndef __riscv_" << item << "\n";
        compat << "    #define __riscv_" << item << " " << item << "\n";
        compat << "#endif\n";
    }
    compat << "#endif\n\n";

    // Reconstruct the file with the compat block inserted after #include <stddef.h>
    std::string header_end = "#include <stddef.h>\n\n";
    size_t insert_pos = content.find(header_end);
    if (insert_pos != std::string::npos) {
        insert_pos += header_end.length();
        content.insert(insert_pos, compat.str());
    } else {
        content = compat.str() + content;
    }

    std::cout << content;

    return 0;
}