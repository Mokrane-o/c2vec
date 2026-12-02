#ifndef C2VEC_SVE_GENERATOR_BASE_H
#define C2VEC_SVE_GENERATOR_BASE_H

#include "../../core/pattern_detector.h" // For OperationAnalysis
#include "../../utils/codegen_config.h"   // For configuration
#include <algorithm>
#include <cctype>
#include <string>
#include <map>
#include <set>
#include <vector>
#include <sstream>

// Type mapping system for different data types
struct SVETypeInfo {
    std::string vtype;      // "vfloat32m1_t", "vint8m2_t", etc.
    std::string load_intrinsic;    // "vle32", "vle8", etc.
    std::string store_intrinsic;   // "vse32", "vse8", etc.
    std::string op_suffix;  // "f" for float, "i" for int, etc.
    std::string type_prefix; // "float", "int8_t", etc.
    std::string c_type;     // "float", "int32_t", etc.
    int element_size;       // bytes per element
};

class SVETypeMapper {
public:
    static std::string getLoadIntrinsicForSEW(const std::string& sew) {
        if (sew == "8") return "__riscv_vle8";
        if (sew == "16") return "__riscv_vle16";
        if (sew == "32") return "__riscv_vle32";
        if (sew == "64") return "__riscv_vle64";
        return "__riscv_vle32";
    }

    static std::string getStoreIntrinsicForSEW(const std::string& sew) {
        if (sew == "8") return "__riscv_vse8";
        if (sew == "16") return "__riscv_vse16";
        if (sew == "32") return "__riscv_vse32";
        if (sew == "64") return "__riscv_vse64";
        return "__riscv_vse32";
    }

    static SVETypeInfo getTypeInfo(const std::string& clang_type, const std::string& sew, const std::string& lmul) {
        SVETypeInfo info;
        
        // Determine base type characteristics. For float-like code generation, the scalar C
        // declaration should mirror the configured SEW because the generated RVV lane type
        // is defined by the build target, not by the original source scalar spelling.
        const bool isFloatLike =
            clang_type.find("double") != std::string::npos ||
            clang_type.find("float") != std::string::npos ||
            clang_type.find("_Float16") != std::string::npos ||
            clang_type.find("__fp16") != std::string::npos;

        if (isFloatLike) {
            info.op_suffix = "f";
            info.type_prefix = "float";
            if (sew == "64") {
                info.c_type = "double";
                info.element_size = 8;
            } else if (sew == "16") {
                info.c_type = "_Float16";
                info.element_size = 2;
            } else {
                info.c_type = "float";
                info.element_size = 4;
            }
        } else if (clang_type.find("int") != std::string::npos) {
            info.op_suffix = "i";
            if (clang_type.find("int8") != std::string::npos || clang_type.find("char") != std::string::npos) {
                info.c_type = "int8_t";
                info.type_prefix = "int8_t";
                info.element_size = 1;
            } else if (clang_type.find("int16") != std::string::npos || clang_type.find("short") != std::string::npos) {
                info.c_type = "int16_t";
                info.type_prefix = "int16_t";
                info.element_size = 2;
            } else {
                info.c_type = "int32_t";
                info.type_prefix = "int32_t";
                info.element_size = 4;
            }
        } else if (clang_type.find("uint") != std::string::npos) {
            info.op_suffix = "u";
            if (clang_type.find("uint8") != std::string::npos || clang_type.find("unsigned char") != std::string::npos) {
                info.c_type = "uint8_t";
                info.type_prefix = "uint8_t";
                info.element_size = 1;
            } else if (clang_type.find("uint16") != std::string::npos || clang_type.find("unsigned short") != std::string::npos) {
                info.c_type = "uint16_t";
                info.type_prefix = "uint16_t";
                info.element_size = 2;
            } else {
                info.c_type = "uint32_t";
                info.type_prefix = "uint32_t";
                info.element_size = 4;
            }
        } else {
            // Default to float32
            info.op_suffix = "f";
            info.type_prefix = "float";
            info.c_type = "float";
            info.element_size = 4;
        }

        info.load_intrinsic = getLoadIntrinsicForSEW(sew);
        info.store_intrinsic = getStoreIntrinsicForSEW(sew);
        
        // Construct vector type
        info.vtype = "v" + info.type_prefix + sew + lmul + "_t";
        
        return info;
    }
};

// SVE-only analysis/configuration support. The RVV generator is independent.
class SVEGeneratorBase {
public:
    SVEGeneratorBase()
        : m_sew(CodegenConfig::sew()),
          m_lmul(CodegenConfig::lmul()),
          m_data_type(CodegenConfig::getDataTypeString()) {
        m_type_info = SVETypeMapper::getTypeInfo(m_data_type, m_sew, m_lmul);
    }

    // Constructor that uses data type from operation analysis
    SVEGeneratorBase(const OperationAnalysis& analysis)
        : m_sew(CodegenConfig::sew()),
          m_lmul(CodegenConfig::lmul()) {
        // Determine data type from operation analysis
        m_data_type = determineDataType(analysis);
        m_type_info = SVETypeMapper::getTypeInfo(m_data_type, m_sew, m_lmul);
    }

    virtual ~SVEGeneratorBase() = default;

    
    void updateTypeInfo(const OperationAnalysis& analysis) {
        m_data_type = determineDataType(analysis);
        m_sew = CodegenConfig::sew();
        m_lmul = CodegenConfig::lmul();
        m_type_info = SVETypeMapper::getTypeInfo(m_data_type, m_sew, m_lmul);
    }

    virtual std::string generate(const OperationAnalysis &analysis,
                               const std::map<std::string, std::vector<std::string>> &arrayDims) = 0;

    void setConfig(const std::string& sew, const std::string& lmul, const std::string& data_type = "float") {
        m_sew = sew;
        m_lmul = normalizeLMUL(lmul);
        m_data_type = data_type;
        m_type_info = SVETypeMapper::getTypeInfo(data_type, sew, lmul);
    }

protected:
    std::string m_sew = "32";
    std::string m_lmul = "m1";
    std::string m_data_type = "float";
    SVETypeInfo m_type_info;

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

    static inline std::string normalizeLMUL(std::string lmul) {
        if (lmul.empty()) return "m1";
        if (lmul.rfind("m", 0) == 0) return lmul; // m1, m2, m4, m8, mf2, ...

        const bool all_digits = std::all_of(lmul.begin(), lmul.end(), [](unsigned char ch) {
            return std::isdigit(ch) != 0;
        });
        if (all_digits) return "m" + lmul; // "1" -> "m1"

        // Fallback: return as-is rather than generating something invalid.
        return lmul;
    }

    static inline bool tryParsePositiveInt(const std::string& raw, int& outVal) {
        std::string s;
        s.reserve(raw.size());
        for (char ch : raw) {
            if (!std::isspace(static_cast<unsigned char>(ch))) s.push_back(ch);
        }
        if (s.empty()) return false;
        if (s[0] == '+') s.erase(s.begin());
        if (s.empty()) return false;
        if (!std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c) != 0; })) {
            return false;
        }
        try {
            int parsed = std::stoi(s);
            if (parsed <= 0) return false;
            outVal = parsed;
            return true;
        } catch (...) {
            return false;
        }
    }

    static inline int lmulToInt(const std::string& lmul) {
        std::string norm = normalizeLMUL(lmul);
        if (norm == "m1") return 1;
        if (norm == "m2") return 2;
        if (norm == "m4") return 4;
        if (norm == "m8") return 8;
        return 1;
    }

    static inline std::string intToLmul(int lmulInt) {
        if (lmulInt <= 1) return "m1";
        if (lmulInt == 2) return "m2";
        if (lmulInt == 4) return "m4";
        return "m8";
    }

    inline void applyLmulHeuristic(const std::string& vectorBoundExpr,
                                   bool /*strideHeavyPath*/,
                                   int accumulatorPressure = 1) {
        const int configuredLMUL = lmulToInt(m_lmul);
        if (configuredLMUL < 4) return;

        int vectorBound = 0;
        const bool hasStaticBound = tryParsePositiveInt(vectorBoundExpr, vectorBound);

        int tunedLMUL = configuredLMUL;
        if (configuredLMUL >= 8) {
            if (!hasStaticBound || accumulatorPressure >= 2) {
                tunedLMUL = 4;
            }
            if (hasStaticBound && vectorBound <= 32) tunedLMUL = std::min(tunedLMUL, 2);
            if (hasStaticBound && vectorBound <= 8) tunedLMUL = 1;
        } else if (configuredLMUL == 4) {
            if (hasStaticBound && vectorBound <= 8) tunedLMUL = 2;
        }

        if (tunedLMUL != configuredLMUL) {
            m_lmul = intToLmul(tunedLMUL);
            m_type_info = SVETypeMapper::getTypeInfo(m_data_type, m_sew, m_lmul);
        }
    }

    inline std::string lmulNorm() const { return normalizeLMUL(m_lmul); }

    inline std::string getTypeSuffix() const {
        return m_type_info.op_suffix + m_sew + lmulNorm();
    }

    virtual std::string vfloat_t() const = 0;

    virtual std::string vint_t() const = 0;

    virtual std::string vuint_t() const = 0;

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

    virtual std::string vbool_t() const = 0;

    inline std::string getIntTypeSuffix() const {
        return "i" + m_sew + lmulNorm();
    }

    inline std::string getUintTypeSuffix() const {
        return "u" + m_sew + lmulNorm();
    }

    virtual std::string getMaskType() const = 0;

    inline std::string getMaskSuffix() const {
        return "b" + std::to_string(maskBitsFor(m_sew, m_lmul));
    }

    static inline std::string getTypeSuffix(const std::string& sew, const std::string& lmul) {
        return "f" + sew + normalizeLMUL(lmul);
    }

    // Reserved C/POSIX identifiers that conflict with standard library functions
    static std::set<std::string> getReservedIdentifiers() {
        static const std::set<std::string> reserved = {
            "index", "rindex", "strchr", "strrchr", "errno", "abort", "abort_async",
            "exit", "malloc", "free", "calloc", "realloc", "alloca", "open", "close",
            "read", "write", "seek", "tell", "printf", "fprintf", "sprintf", "scanf",
            "fscanf", "sscanf", "getchar", "putchar", "gets", "puts", "fgets", "fputs",
            "fopen", "fclose", "fread", "fwrite", "fseek", "ftell", "rewind", "feof",
            "ferror", "clearerr", "rename", "remove", "tmpfile", "tmpnam", "mktemp",
            "stat", "fstat", "lstat", "access", "chmod", "chown", "chdir", "getcwd",
            "mkdir", "rmdir", "opendir", "readdir", "closedir", "seekdir", "telldir",
            "div", "ldiv", "lldiv", "remainder", "fmod", "modf", "frexp", "ldexp",
            "scalb", "scalbln", "nextafter", "nexttoward", "logb", "ilogb", "copysign",
            "fdim", "fmax", "fmin", "maxint", "minint", "FLT_MAX", "FLT_MIN", "DBL_MAX",
            "RAND_MAX", "EOF", "NULL", "size", "count", "index", "key", "value"
        };
        return reserved;
    }

    // Sanitize variable name by adding __rvv_ prefix if it collides with reserved identifiers
    static std::string sanitizeVariableName(const std::string& var) {
        static const auto reserved = getReservedIdentifiers();
        if (reserved.count(var) > 0) {
            return "__rvv_" + var;
        }
        return var;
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

    bool hasIndexVar(const std::string& idxStr, const std::string& var) const {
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

    /**
     * @brief Generates the core Vector-Scalar Multiply-Accumulate instruction.
     * This abstracts the "MatMul" part of a convolution or GEMM.
     * 
     * @param accVar Name of the accumulator vector variable.
     * @param scalarVar Name of the scalar variable (e.g. weight).
     * @param vectorVar Name of the vector variable (e.g. input sliding window).
     * @param vlVar Name of the vector length variable.
     * @return std::string The partial C code string: "acc = __riscv_vfmacc...(acc, scalar, vector, vl);\n"
     */
    virtual std::string generateMacKernel(const std::string& accVar, 
                                       const std::string& scalarVar, 
                                       const std::string& vectorVar, 
                                       const std::string& vlVar) const = 0;

    // --- Generator Builder Helpers (DRY) ---
    inline void line(std::stringstream& ss, int d, const std::string& txt) const {
        ss << std::string(d * 4, ' ') << txt << "\n";
    }

    inline void loop(std::stringstream& ss, int d, const std::string& v, const std::string& b) const {
        line(ss, d, "for (uint32_t " + v + " = 0; " + v + " < " + b + "; ++" + v + ") {");
        // push marker for a normal loop (empty string)
        loopSmStack.push_back("");
    }

    virtual void smLoop(std::stringstream& ss, int d, const std::string& v, const std::string& lim) const = 0;

    virtual void smLoopRange(std::stringstream& ss, int d, const std::string& v,
                            const std::string& start, const std::string& lim) const = 0;

    virtual void smLoopNoAlias(std::stringstream& ss, int d, const std::string& v, const std::string& lim) const = 0;

    // Stack to record whether each open loop is an sm-loop (non-empty string) or normal loop (empty string)
    mutable std::vector<std::string> loopSmStack;

    inline void end(std::stringstream& ss, int d) const {
        // Pop the loop marker for the loop we're closing
        if (!loopSmStack.empty()) {
            std::string marker = loopSmStack.back();
            loopSmStack.pop_back();
            // If marker is non-empty, it's an smLoop and we should emit the increment
            if (!marker.empty()) {
                int bodyIndent = d > 0 ? d : 0;
                std::string desired = marker + "_rvv += vl;";
                std::string current = ss.str();
                bool already = false;
                size_t pos = current.find_last_not_of(" \n\r\t");
                if (pos != std::string::npos) {
                    size_t lineStart = current.rfind('\n', pos);
                    if (lineStart == std::string::npos) lineStart = 0; else lineStart += 1;
                    std::string lastLine = current.substr(lineStart, pos - lineStart + 1);
                    size_t firstNon = lastLine.find_first_not_of(' ');
                    if (firstNon != std::string::npos) lastLine = lastLine.substr(firstNon);
                    if (lastLine == desired) already = true;
                }
                if (!already) {
                    line(ss, bodyIndent, desired);
                }
            }
        }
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

    inline std::string getTypedArrayBasePtr(const std::string& name,
                                            const std::map<std::string, std::vector<std::string>>& arrayDims,
                                            bool isConst = false) const {
        std::stringstream ss;
        auto it = arrayDims.find(name);
        if (it != arrayDims.end() && !it->second.empty()) {
            ss << "&" << name;
            for (size_t i = 0; i < it->second.size(); ++i) ss << "[0]";
        } else {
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

    virtual std::string generateVsetvl(size_t limit) = 0;

    inline bool needsFp16IntrinsicPointerCast() const {
        return m_type_info.op_suffix == "f" && m_sew == "16";
    }

    inline std::string castLoadPointerForIntrinsic(const std::string& access) const {
        if (needsFp16IntrinsicPointerCast()) {
            return "C2RVV_CONST_F16_PTR(" + access + ")";
        }
        return access;
    }

    inline std::string castStorePointerForIntrinsic(const std::string& access) const {
        if (needsFp16IntrinsicPointerCast()) {
            return "C2RVV_F16_PTR(" + access + ")";
        }
        return access;
    }

    virtual std::string generateVle(const std::string& access, const std::string& vl) = 0;

    virtual std::string generateVlse(const std::string& access, const std::string& stride, const std::string& vl) = 0;
    
    virtual std::string generateVfmul(const std::string& v1, const std::string& v2, const std::string& vl) = 0;

    virtual std::string generateVfadd(const std::string& v1, const std::string& v2, const std::string& vl) = 0;
    virtual std::string generateVfadd_vf(const std::string& v, const std::string& s, const std::string& vl) = 0;

    virtual std::string generateVfsub(const std::string& v1, const std::string& v2, const std::string& vl) = 0;

    virtual std::string generateVfsub_vf(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateVfdiv_vf(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateVfredmax(const std::string& vSrc, const std::string& vZero, const std::string& vl) = 0;

    virtual std::string generateVfredusum(const std::string& vSrc, const std::string& vZero, const std::string& vl) = 0;

    virtual std::string generateVfmax(const std::string& v1, const std::string& v2, const std::string& vl) = 0;

    virtual std::string generateVfmax_vf(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateVfneg(const std::string& v1, const std::string& vl) = 0;

    virtual std::string generateVfrdiv_vf(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateVfmv_v_f(const std::string& scalar, const std::string& vl) = 0;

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

    virtual std::string generateVfmacc_vf(const std::string& acc, const std::string& scalar, const std::string& vector, const std::string& vl) = 0;

    inline std::string getScalarTypeSuffix() const {
        if (m_type_info.c_type == "_Float16" || m_type_info.c_type == "__fp16") return "f16";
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

    virtual std::string generateVfmv_f_s(const std::string& vSrc) = 0;

    virtual std::string generateVse(const std::string& access, const std::string& vsrc, const std::string& vl) = 0;

    virtual std::string generateVsse(const std::string& access, const std::string& stride, const std::string& vsrc, const std::string& vl) = 0;

    virtual std::string generateVsetvlmax() = 0;

    virtual std::string generateVsetvlLoopHeader(const std::string& var, const std::string& limit, const std::string& indent) = 0;

    virtual std::string generateScalarMul(const std::string& vSrc, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateScalarAdd(const std::string& vSrc, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateManualSum(const std::string& accReg, const std::string& vl) = 0;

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

    // Integer arithmetic intrinsics
    virtual std::string generateVadd_vx(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateVsub_vx(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateVmul_vx(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateVmv_v_x(const std::string& scalar, const std::string& vl) = 0;

    // Unsigned integer arithmetic intrinsics
    virtual std::string generateVadd_vx_u(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateVmul_vx_u(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    // Unsigned integer intrinsics
    virtual std::string generateVid_v(const std::string& vl) = 0;

    // Vector move operations for different types
    virtual std::string generateVmv_v_f(const std::string& scalar, const std::string& vl) = 0;

    // Indexed load/store operations
    virtual std::string generateVluxei(const std::string& base, const std::string& indices, const std::string& vl) = 0;

    virtual std::string generateVsuxei(const std::string& base, const std::string& indices, const std::string& data, const std::string& vl) = 0;

    // Reinterpret cast operations for type conversion
    virtual std::string generateVreinterpret(const std::string& from_type, const std::string& to_type, const std::string& vector) = 0;

    // Boundary check operations (typically integer)
    virtual std::string generateVmslt_vx(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;

    virtual std::string generateVmsgt_vx(const std::string& v1, const std::string& scalar, const std::string& vl) = 0;
};

#endif // C2VEC_SVE_GENERATOR_BASE_H
