#ifndef RVV_INTRINSICS_TYPE_CONV_H
#define RVV_INTRINSICS_TYPE_CONV_H

#include "rvv_type_mapper.h"
#include "utils/codegen_config.h"
#include <string>

class RVVTypeConvIntrinsics {
protected:
    RVVTypeInfo m_type_info;

    void setTypeInfo(const RVVTypeInfo& info) { m_type_info = info; }

public:
    // Type Conversion Operations
    inline std::string generateVreinterpret(const std::string& from_type, const std::string& to_type, const std::string& vector) {
        return "__riscv_vreinterpret_v_" + from_type + "_" + to_type + "(" + vector + ")";
    }
};

#endif // RVV_INTRINSICS_TYPE_CONV_H