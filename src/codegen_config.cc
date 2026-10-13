#include "utils/codegen_config.h"

std::string CodegenConfig::getDataTypeString() {
    switch (dataType()) {
        case DataType::FLOAT32: return "float";
        case DataType::FLOAT64: return "double";
        case DataType::INT8: return "int8_t";
        case DataType::INT16: return "int16_t";
        case DataType::INT32: return "int32_t";
        case DataType::UINT8: return "uint8_t";
        case DataType::UINT16: return "uint16_t";
        case DataType::UINT32: return "uint32_t";
        default: return "float";
    }
}