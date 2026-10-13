#ifndef RVV_INTRINSICS_MATH_H
#define RVV_INTRINSICS_MATH_H

#include "rvv_type_mapper.h"
#include "utils/codegen_config.h"
#include <string>
#include <sstream>
#include <algorithm>

class RVVMathIntrinsics {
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

    inline std::string getScalarTypeSuffix() const {
        if (m_type_info.c_type == "float") return "f32";
        if (m_type_info.c_type == "double") return "f64";
        if (m_type_info.c_type == "int8_t") return "i8";
        if (m_type_info.c_type == "int16_t") return "i16";
        if (m_type_info.c_type == "int32_t") return "i32";
        if (m_type_info.c_type == "uint8_t") return "u8";
        if (m_type_info.c_type == "uint16_t") return "u16";
        if (m_type_info.c_type == "uint32_t") return "u32";
        return "f32"; // default
    }

public:
    // Math Operations
    inline std::string generateVfredmax(const std::string& vSrc, const std::string& vZero, const std::string& vl) {
        return "__riscv_vfredmax_vs_" + getTypeSuffix() + "_" + getTypeSuffix() + "(" + vSrc + ", " + vZero + ", " + vl + ")";
    }

    inline std::string generateVfredusum(const std::string& vSrc, const std::string& vZero, const std::string& vl) {
        return "__riscv_vfredusum_vs_" + getTypeSuffix() + "_" + getTypeSuffix() + "(" + vSrc + ", " + vZero + ", " + vl + ")";
    }

    inline std::string generateVfmax(const std::string& v1, const std::string& v2, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "max" : "max");
        return "vf" + op + "_vv_" + getTypeSuffix() + "(" + v1 + ", " + v2 + ", " + vl + ")";
    }

    inline std::string generateVfmax_vf(const std::string& v1, const std::string& scalar, const std::string& vl) {
        std::string op = (m_type_info.op_suffix == "f" ? "max" : "max");
        return "vf" + op + "_vf_" + getTypeSuffix() + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateVfneg(const std::string& v1, const std::string& vl) {
        return "vfneg_v_" + getTypeSuffix() + "(" + v1 + ", " + vl + ")";
    }

    inline std::string generateVfrdiv_vf(const std::string& v1, const std::string& scalar, const std::string& vl) {
        return "vfrdiv_vf_" + getTypeSuffix() + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateVfmv_v_f(const std::string& scalar, const std::string& vl) {
        return "__riscv_vfmv_v_f_" + getTypeSuffix() + "(" + scalar + ", " + vl + ")";
    }

    inline std::string generateVfmv_f_s(const std::string& vSrc) {
        return "__riscv_vfmv_f_s_" + getTypeSuffix() + "_" + getScalarTypeSuffix() + "(" + vSrc + ")";
    }

    // Utility Functions
    inline std::string getZeroValue() const {
        if (m_type_info.op_suffix == "f") {
            return m_type_info.c_type == "double" ? "0.0" : "0.0f";
        } else {
            return "0";
        }
    }

    inline std::string getNegativeInfinity() const {
        if (m_type_info.op_suffix == "f") {
            return "-INFINITY";
        } else {
            return m_type_info.c_type == "int32_t" ? "INT32_MIN" : "INT8_MIN"; // approximate
        }
    }

    inline std::string generateManualSum(const std::string& accReg, const std::string& vl) {
        std::stringstream ss;
        ss << "                " << m_type_info.c_type << " sum = 0.0" << (m_type_info.c_type == "float" ? "f" : "") << ";\n";
        ss << "                for (size_t idx = 0; idx < " << vl << "; idx++) {\n";
        ss << "                    sum += ((" << m_type_info.c_type << "*)&" << accReg << ")[idx];\n";
        ss << "                }\n";
        return ss.str();
    }
};

#endif // RVV_INTRINSICS_MATH_H