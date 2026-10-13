#ifndef RVV_TYPE_MAPPER_H
#define RVV_TYPE_MAPPER_H

#include <string>

// Type mapping system for different data types
struct RVVTypeInfo {
    std::string vtype;      // "vfloat32m1_t", "vint8m2_t", etc.
    std::string load_intrinsic;    // "vle32", "vle8", etc.
    std::string store_intrinsic;   // "vse32", "vse8", etc.
    std::string op_suffix;  // "f" for float, "i" for int, etc.
    std::string type_prefix; // "float", "int8_t", etc.
    std::string c_type;     // "float", "int32_t", etc.
    int element_size;       // bytes per element
};

class TypeMapper {
public:
    static RVVTypeInfo getTypeInfo(const std::string& clang_type, const std::string& sew, const std::string& lmul) {
        RVVTypeInfo info;
        
        // Determine base type characteristics
        if (clang_type.find("double") != std::string::npos ||
            clang_type.find("float") != std::string::npos ||
            clang_type.find("_Float16") != std::string::npos ||
            clang_type.find("__fp16") != std::string::npos) {
            info.op_suffix = "f";
            info.type_prefix = "float";
            if (clang_type.find("double") != std::string::npos) {
                info.c_type = "double";
                info.element_size = 8;
                info.load_intrinsic = "vle64";
                info.store_intrinsic = "vse64";
            } else if (clang_type.find("16") != std::string::npos || clang_type.find("fp16") != std::string::npos || clang_type.find("_Float16") != std::string::npos) {
                info.c_type = "_Float16";
                info.element_size = 2;
                info.load_intrinsic = "vle16";
                info.store_intrinsic = "vse16";
            } else {
                info.c_type = "float";
                info.element_size = 4;
                info.load_intrinsic = "vle32";
                info.store_intrinsic = "vse32";
            }
        } else if (clang_type.find("int") != std::string::npos) {
            info.op_suffix = "i";
            if (clang_type.find("int8") != std::string::npos || clang_type.find("char") != std::string::npos) {
                info.c_type = "int8_t";
                info.type_prefix = "int8_t";
                info.element_size = 1;
                info.load_intrinsic = "vle8";
                info.store_intrinsic = "vse8";
            } else if (clang_type.find("int16") != std::string::npos || clang_type.find("short") != std::string::npos) {
                info.c_type = "int16_t";
                info.type_prefix = "int16_t";
                info.element_size = 2;
                info.load_intrinsic = "vle16";
                info.store_intrinsic = "vse16";
            } else {
                info.c_type = "int32_t";
                info.type_prefix = "int32_t";
                info.element_size = 4;
                info.load_intrinsic = "vle32";
                info.store_intrinsic = "vse32";
            }
        } else if (clang_type.find("uint") != std::string::npos) {
            info.op_suffix = "u";
            if (clang_type.find("uint8") != std::string::npos || clang_type.find("unsigned char") != std::string::npos) {
                info.c_type = "uint8_t";
                info.type_prefix = "uint8_t";
                info.element_size = 1;
                info.load_intrinsic = "vle8";
                info.store_intrinsic = "vse8";
            } else if (clang_type.find("uint16") != std::string::npos || clang_type.find("unsigned short") != std::string::npos) {
                info.c_type = "uint16_t";
                info.type_prefix = "uint16_t";
                info.element_size = 2;
                info.load_intrinsic = "vle16";
                info.store_intrinsic = "vse16";
            } else {
                info.c_type = "uint32_t";
                info.type_prefix = "uint32_t";
                info.element_size = 4;
                info.load_intrinsic = "vle32";
                info.store_intrinsic = "vse32";
            }
        } else {
            // Default to float32
            info.op_suffix = "f";
            info.type_prefix = "float";
            info.c_type = "float";
            info.element_size = 4;
            info.load_intrinsic = "vle32";
            info.store_intrinsic = "vse32";
        }
        
        // Construct vector type
        info.vtype = "v" + info.type_prefix + sew + lmul + "_t";
        
        return info;
    }
};

#endif // RVV_TYPE_MAPPER_H