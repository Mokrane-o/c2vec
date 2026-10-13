#ifndef RVV_INTRINSICS_LOAD_STORE_H
#define RVV_INTRINSICS_LOAD_STORE_H

#include "rvv_type_mapper.h"
#include "utils/codegen_config.h"
#include <string>
#include <sstream>
#include <algorithm>

class RVVLoadStoreIntrinsics {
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

public:
    // Load/Store Operations
    inline std::string generateVle(const std::string& access, const std::string& vl) {
        return m_type_info.load_intrinsic + "_v_" + getTypeSuffix() + "(" + access + ", " + vl + ")";
    }

    inline std::string generateVlse(const std::string& access, const std::string& stride, const std::string& vl) {
        return "__riscv_vlse" + CodegenConfig::sew() + "_v_" + getTypeSuffix() + "(" + access + ", " + stride + ", " + vl + ")";
    }

    inline std::string generateVse(const std::string& access, const std::string& vsrc, const std::string& vl) {
        return m_type_info.store_intrinsic + "_v_" + getTypeSuffix() + "(" + access + ", " + vsrc + ", " + vl + ")";
    }

    inline std::string generateVsse(const std::string& access, const std::string& stride, const std::string& vsrc, const std::string& vl) {
        return "vsse" + CodegenConfig::sew() + "_v_" + getTypeSuffix() + "(" + access + ", " + stride + ", " + vsrc + ", " + vl + ")";
    }

    inline std::string generateVsetvl(size_t limit) {
        return "__riscv_vsetvl_e" + CodegenConfig::sew() + lmulNorm() + "(" + std::to_string(limit) + " - i)";
    }

    inline std::string generateVsetvlmax() {
        return "vsetvlmax_e" + CodegenConfig::sew() + lmulNorm() + "()";
    }

    inline std::string generateVsetvlLoopHeader(const std::string& var, const std::string& limit, const std::string& indent) {
        std::stringstream ss;
        ss << indent << "for (size_t " << var << "_rvv = 0; " << var << "_rvv < " << limit << "; ) {\n";
        ss << indent << "    size_t vl = vsetvl_e" << CodegenConfig::sew() + lmulNorm() + "(" << limit << " - " << var << "_rvv);\n";
        ss << indent << "    uint32_t " << var << " = " << var << "_rvv;\n";
        return ss.str();
    }

    // Indexed load/store operations
    inline std::string generateVluxei(const std::string& base, const std::string& indices, const std::string& vl) {
        return "vluxei" + CodegenConfig::sew() + "_v_" + getTypeSuffix() + "(" + base + ", " + indices + ", " + vl + ")";
    }

    inline std::string generateVsuxei(const std::string& base, const std::string& indices, const std::string& data, const std::string& vl) {
        return "vsuxei" + CodegenConfig::sew() + "_v_" + getTypeSuffix() + "(" + base + ", " + indices + ", " + data + ", " + vl + ")";
    }

    inline std::string getTypeSuffix() const {
        return m_type_info.op_suffix + CodegenConfig::sew() + lmulNorm();
    }
};

#endif // RVV_INTRINSICS_LOAD_STORE_H