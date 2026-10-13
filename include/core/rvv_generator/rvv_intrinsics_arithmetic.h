#ifndef RVV_INTRINSICS_ARITHMETIC_H
#define RVV_INTRINSICS_ARITHMETIC_H

#include "rvv_type_mapper.h"
#include "utils/codegen_config.h"
#include <algorithm>
#include <string>

class RVVArithmeticIntrinsics {
protected:
    RVVTypeInfo m_type_info;

    void setTypeInfo(const RVVTypeInfo& info) { m_type_info = info; }

    static inline std::string normalizeLMUL(std::string lmul) {
        if (lmul.empty()) return "m1";
        if (lmul.rfind("m", 0) == 0) return lmul;

        const bool all_digits = std::all_of(lmul.begin(), lmul.end(), [](unsigned char ch) {
            return std::isdigit(ch) != 0;
        });
        if (all_digits) return "m" + lmul;

        return lmul;
    }

    inline std::string lmulNorm() const { return normalizeLMUL(CodegenConfig::lmul()); }

    inline std::string getTypeSuffix() const {
        return m_type_info.op_suffix + CodegenConfig::sew() + lmulNorm();
    }

    inline std::string getIntTypeSuffix() const {
        return "i" + CodegenConfig::sew() + lmulNorm();
    }

    inline std::string getUintTypeSuffix() const {
        return "u" + CodegenConfig::sew() + lmulNorm();
    }

public:
    // Arithmetic Operations
    inline std::string generateVfmul(const std::string& v1, const std::string& v2, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "mul" : "mul");
        return "vf" + op + "_vv_" + getTypeSuffix() + "(" + v1 + ", " + v2 + ", " + vl + ")";
    }

    inline std::string generateVfadd(const std::string& v1, const std::string& v2, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "add" : "add");
        return "vf" + op + "_vv_" + getTypeSuffix() + "(" + v1 + ", " + v2 + ", " + vl + ")";
    }

    inline std::string generateVfsub(const std::string& v1, const std::string& v2, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "sub" : "sub");
        return "vf" + op + "_vv_" + getTypeSuffix() + "(" + v1 + ", " + v2 + ", " + vl + ")";
    }

    inline std::string generateVfsub_vf(const std::string& v1, const std::string& scalar, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "sub" : "sub");
        return "vf" + op + "_vf_" + getTypeSuffix() + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateVfdiv_vf(const std::string& v1, const std::string& scalar, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "div" : "div");
        return "vf" + op + "_vf_" + getTypeSuffix() + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateVfdiv_vv(const std::string& v1, const std::string& v2, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "div" : "div");
        return "vf" + op + "_vv_" + getTypeSuffix() + "(" + v1 + ", " + v2 + ", " + vl + ")";
    }

    inline std::string generateVfmacc_vf(const std::string& acc, const std::string& scalar, const std::string& vector, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "macc" : "macc");
        return "vf" + op + "_vf_" + getTypeSuffix() + "(" + acc + ", " + scalar + ", " + vector + ", " + vl + ")";
    }

    inline std::string generateScalarMul(const std::string& vSrc, const std::string& scalar, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "mul" : "mul");
        return "vf" + op + "_vf_" + getTypeSuffix() + "(" + vSrc + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateScalarAdd(const std::string& vSrc, const std::string& scalar, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "add" : "add");
        return "vf" + op + "_vf_" + getTypeSuffix() + "(" + vSrc + ", " + scalar + ", " + vl + ")";
    }

    // Integer arithmetic intrinsics
    inline std::string generateVadd_vx(const std::string& v1, const std::string& scalar, const std::string& vl) {
        return "vadd_vx_" + getIntTypeSuffix() + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateVsub_vx(const std::string& v1, const std::string& scalar, const std::string& vl) {
        return "vsub_vx_" + getIntTypeSuffix() + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateVmul_vx(const std::string& v1, const std::string& scalar, const std::string& vl) {
        return "__riscv_vmul_vx_" + getIntTypeSuffix() + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateVmv_v_x(const std::string& scalar, const std::string& vl) {
        return "vmv_v_x_" + getIntTypeSuffix() + "(" + scalar + ", " + vl + ")";
    }

    // Unsigned integer arithmetic intrinsics
    inline std::string generateVadd_vx_u(const std::string& v1, const std::string& scalar, const std::string& vl) {
        return "vadd_vx_" + getUintTypeSuffix() + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateVmul_vx_u(const std::string& v1, const std::string& scalar, const std::string& vl) {
        return "__riscv_vmul_vx_" + getUintTypeSuffix() + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    // Unsigned integer intrinsics
    inline std::string generateVid_v(const std::string& vl) {
        return "__riscv_vid_v_" + getUintTypeSuffix() + "(" + vl + ")";
    }

    // Vector move operations for different types
    inline std::string generateVmv_v_f(const std::string& scalar, const std::string& vl) {
        if (m_type_info.op_suffix == "f") {
            return "__riscv_vfmv_v_f_" + getTypeSuffix() + "(" + scalar + ", " + vl + ")";
        } else {
            return "vmv_v_x_" + getIntTypeSuffix() + "(" + scalar + ", " + vl + ")";
        }
    }

    /**
     * @brief Generates the core Vector-Scalar Multiply-Accumulate instruction.
     * This abstracts the "MatMul" part of a convolution or GEMM.
     * 
     * @param accVar Name of the accumulator vector variable.
     * @param scalarVar Name of the scalar variable (e.g. weight).
     * @param vectorVar Name of the vector variable (e.g. input sliding window).
     * @param vlVar Name of the vector length variable.
     * @return std::string The partial C code string: "acc = vfmacc...(acc, scalar, vector, vl);\n"
     */
    inline std::string generateMacKernel(const std::string& accVar, 
                                       const std::string& scalarVar, 
                                       const std::string& vectorVar, 
                                       const std::string& vlVar) const {
        // vfmacc.vf vd, vs1, vs2, vm   =>  vd[i] += scalar * vs2[i]
        // Intrinsic: vfmacc_vf_f32m1(acc, scalar, vector, vl)
        return accVar + " = vf" + (m_type_info.op_suffix == "f" ? "macc" : "macc") + "_vf_" + getTypeSuffix() + "(" + accVar + ", " + scalarVar + ", " + vectorVar + ", " + vlVar + ");\n";
    }
};

#endif // RVV_INTRINSICS_ARITHMETIC_H