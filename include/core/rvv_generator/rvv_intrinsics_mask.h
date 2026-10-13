#ifndef RVV_INTRINSICS_MASK_H
#define RVV_INTRINSICS_MASK_H

#include "rvv_type_mapper.h"
#include "utils/codegen_config.h"
#include <string>
#include <algorithm>

class RVVMaskIntrinsics {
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

    inline std::string getIntTypeSuffix() const {
        return "i" + CodegenConfig::sew() + lmulNorm();
    }

    static inline int maskBitsFor(const std::string& sew, const std::string& lmul) {
        int sewBits = 32;
        try {
            sewBits = std::stoi(sew);
        } catch (...) {
            sewBits = 32;
        }

        const std::string norm = normalizeLMUL(lmul);
        int numerator = 1;
        int denominator = 1;

        if (norm == "m2") numerator = 2;
        else if (norm == "m4") numerator = 4;
        else if (norm == "m8") numerator = 8;
        else if (norm == "mf2") denominator = 2;
        else if (norm == "mf4") denominator = 4;
        else if (norm == "mf8") denominator = 8;

        int maskBits = (sewBits * denominator) / numerator;
        if (maskBits < 1) maskBits = 1;
        if (maskBits > 64) maskBits = 64;
        return maskBits;
    }

    inline std::string getMaskType() const {
        return "vbool" + std::to_string(maskBitsFor(CodegenConfig::sew(), CodegenConfig::lmul())) + "_t";
    }

public:
    // Mask and Boundary Operations
    inline std::string generateVmslt_vx(const std::string& v1, const std::string& scalar, const std::string& vl) {
        return "__riscv_vmslt_vx_" + getIntTypeSuffix() + "_b" + std::to_string(maskBitsFor(CodegenConfig::sew(), CodegenConfig::lmul())) + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }

    inline std::string generateVmsgt_vx(const std::string& v1, const std::string& scalar, const std::string& vl) {
        return "vmsgt_vx_" + getIntTypeSuffix() + "_b" + std::to_string(maskBitsFor(CodegenConfig::sew(), CodegenConfig::lmul())) + "(" + v1 + ", " + scalar + ", " + vl + ")";
    }
};

#endif // RVV_INTRINSICS_MASK_H