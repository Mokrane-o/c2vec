#ifndef RVV_GENERATOR_H
#define RVV_GENERATOR_H

#include "rvv_intrinsics_load_store.h"
#include "rvv_intrinsics_arithmetic.h"
#include "rvv_intrinsics_math.h"
#include "rvv_intrinsics_mask.h"
#include "rvv_intrinsics_type_conv.h"
#include "../../core/pattern_detector.h" // For OperationAnalysis
#include "../../utils/codegen_config.h"   // For configuration
#include <algorithm>
#include <cctype>
#include <string>
#include <map>
#include <vector>
#include <sstream>

// Base Class for Code Generation
class RVVGenerator : public RVVLoadStoreIntrinsics,
                     public RVVArithmeticIntrinsics,
                     public RVVMathIntrinsics,
                     public RVVMaskIntrinsics,
                     public RVVTypeConvIntrinsics {
public:
    RVVGenerator()
        : m_data_type(CodegenConfig::getDataTypeString()) {
        m_type_info = TypeMapper::getTypeInfo(m_data_type, CodegenConfig::sew(), CodegenConfig::lmul());
        setTypeInfo(m_type_info);
    }

    // Constructor that uses data type from operation analysis
    RVVGenerator(const OperationAnalysis& analysis)
        : m_data_type(determineDataType(analysis)) {
        m_type_info = TypeMapper::getTypeInfo(m_data_type, CodegenConfig::sew(), CodegenConfig::lmul());
        setTypeInfo(m_type_info);
    }

    virtual ~RVVGenerator() = default;

    virtual std::string generate(const OperationAnalysis &analysis,
                               const std::map<std::string, std::vector<std::string>> &arrayDims) = 0;

    void setConfig(const std::string& sew, const std::string& lmul, const std::string& data_type = "float") {
        // Note: This method is deprecated since SEW and LMUL are now global
        // The sew and lmul parameters are ignored and global config is used
        m_data_type = data_type;
        m_type_info = TypeMapper::getTypeInfo(data_type, CodegenConfig::sew(), CodegenConfig::lmul());
        setTypeInfo(m_type_info);
    }

protected:
    std::string m_data_type = "float";

    // Determine data type from operation analysis
    std::string determineDataType(const OperationAnalysis& analysis) {
        // Check output array first, then input arrays
        auto checkArrayType = [&](const std::string& arrayName) -> std::string {
            auto it = analysis.arrayDataTypes.find(arrayName);
            if (it != analysis.arrayDataTypes.end()) {
                return it->second;
            }
            return "";
        };

        std::string dataType;
        if (!analysis.outputArray.empty()) {
            dataType = checkArrayType(analysis.outputArray);
        }

        if (dataType.empty() && !analysis.inputArrays.empty()) {
            for (const auto& input : analysis.inputArrays) {
                dataType = checkArrayType(input);
                if (!dataType.empty()) break;
            }
        }

        // For operations that involve index calculations (like convolution boundary handling),
        // we need integer types for index vectors, even if the data is float
        if (dataType.empty() || dataType.find("float") != std::string::npos) {
            // Check if this operation involves index arithmetic that would benefit from int types
            bool hasIndexArithmetic = false;
            for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
                for (const auto& idx : acc.indexExpressions) {
                    // Look for patterns that suggest index calculations: arithmetic with loop variables
                    if (idx.find('+') != std::string::npos || idx.find('-') != std::string::npos ||
                        idx.find('*') != std::string::npos || idx.find('/') != std::string::npos) {
                        hasIndexArithmetic = true;
                        break;
                    }
                }
                if (hasIndexArithmetic) break;
            }

            // If we have index arithmetic and the data type is float, we might need int for indices
            // But for now, keep the existing behavior and let vint_t() handle int types specifically
        }

        // Fallback to config if no type found
        return dataType.empty() ? CodegenConfig::getDataTypeString() : dataType;
    }

    // --- Generator Builder Helpers (DRY) ---
    inline void line(std::stringstream& ss, int d, const std::string& txt) const {
        ss << std::string(d * 4, ' ') << txt << "\n";
    }

    inline void loop(std::stringstream& ss, int d, const std::string& v, const std::string& b) const {
        line(ss, d, "for (uint32_t " + v + " = 0; " + v + " < " + b + "; ++" + v + ") {");
    }

    inline void smLoop(std::stringstream& ss, int d, const std::string& v, const std::string& lim) const {
        line(ss, d, "for (uint32_t " + v + "_rvv = 0; " + v + "_rvv < " + lim + "; ) {");
        line(ss, d + 1, "size_t vl = vsetvl_e" + CodegenConfig::sew() + lmulNorm() + "(" + lim + " - " + v + "_rvv);");
        line(ss, d + 1, "uint32_t " + v + " = " + v + "_rvv;");
    }

    inline void end(std::stringstream& ss, int d) const {
        int indent = d > 0 ? d - 1 : 0;
        line(ss, indent, "}");
    }

    /**
     * @brief Generates a flattened float pointer for a multi-dimensional array.
     * e.g., (float*)&tensor[0][0][0]
     */
    inline std::string getFlattenedPtr(const std::string& name, 
                                     const std::map<std::string, std::vector<std::string>>& arrayDims, 
                                     bool isConst = false) const {
        std::stringstream ss;
        auto it = arrayDims.find(name);
        if (it != arrayDims.end() && !it->second.empty()) {
            ss << "(" << (isConst ? "const " : "") << m_type_info.c_type << "*)&" << name;
            for (size_t i = 0; i < it->second.size(); ++i) ss << "[0]";
        } else {
            // If it's a pointer or already flat. (float*) decays arrays correctly too.
            ss << "(" << (isConst ? "const " : "") << m_type_info.c_type << "*)" << name;
        }
        return ss.str();
    }

    // --- RVV Intrinsic Wrappers ---
    inline std::string generateArrayAccess(const std::string& name, const std::vector<std::string>& indices) {
        std::string ret = name;
        for (const auto& idx : indices) ret += "[" + idx + "]";
        return ret;
    }

    std::string getAccessIdx(const std::string& name, const OperationAnalysis& analysis) {
        std::vector<std::string> parts = getAccessIdxComponents(name, analysis);
        if (parts.empty()) return "";
        std::string res;
        for (const auto& p : parts) res += "[" + p + "]";
        return res;
    }

    std::vector<std::string> getAccessIdxComponents(const std::string& name, const OperationAnalysis& analysis) {
        std::vector<std::string> best;
        for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
            if (acc.arrayName == name) {
                if (acc.indexExpressions.size() >= best.size()) {
                    best = acc.indexExpressions;
                }
            }
        }
        return best;
    }

    bool hasIndexVar(const std::string& idxStr, const std::string& var) {
        if (var.empty()) return false;
        size_t pos = 0;
        while ((pos = idxStr.find(var, pos)) != std::string::npos) {
            const size_t end = pos + var.size();
            const bool startOk = pos == 0 ||
                !(std::isalnum(static_cast<unsigned char>(idxStr[pos - 1])) || idxStr[pos - 1] == '_');
            const bool endOk = end == idxStr.size() ||
                !(std::isalnum(static_cast<unsigned char>(idxStr[end])) || idxStr[end] == '_');
            if (startOk && endOk) return true;
            ++pos;
        }
        return false;
    }

    // --- Helper Utilities ---
    static inline std::string getBatchIndices(const OperationAnalysis &analysis, const std::string& arrayName, size_t exclude = 2) {
        std::stringstream ss;
        for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
            if (acc.arrayName == arrayName) {
                const auto& indices = acc.indexExpressions;
                if (indices.size() > exclude) {
                    for (size_t i = 0; i < indices.size() - exclude; ++i) {
                        if (!indices[i].empty()) {
                            ss << "[" << indices[i] << "]";
                        }
                    }
                }
                return ss.str();
            }
        }
        return "";
    }

    static inline std::string getIndicesBefore(const OperationAnalysis &analysis, const std::string& arrayName, const std::string& skipIdx) {
        std::stringstream ss;
        for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
            if (acc.arrayName == arrayName) {
                const auto& indices = acc.indexExpressions;
                for (const auto& idx : indices) {
                    if (idx == skipIdx) break;
                    ss << "[" << idx << "]";
                }
                return ss.str();
            }
        }
        return "";
    }

    static inline std::string getIndicesAfter(const OperationAnalysis &analysis, const std::string& arrayName, const std::string& skipIdx) {
        std::stringstream ss;
        bool found = false;
        for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
            if (acc.arrayName == arrayName) {
                const auto& indices = acc.indexExpressions;
                for (const auto& idx : indices) {
                    if (found) {
                        ss << "[" << idx << "]";
                    }
                    if (idx == skipIdx) found = true;
                }
                return ss.str();
            }
        }
        return "";
    }
};

#endif // RVV_GENERATOR_H