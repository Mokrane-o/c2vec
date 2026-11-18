#ifndef RESHAPE_GENERATOR_H
#define RESHAPE_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include <map>
#include <string>
#include <vector>
#include <sstream>
#include <limits>

class ReshapeGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        std::stringstream ss;

        if (analysis.inputArrays.empty() || analysis.outputArray.empty()) {
            return "// Error: Reshape operation missing input/output arrays\n";
        }

        const std::string input = analysis.inputArrays[0];
        const std::string output = analysis.outputArray;

        // Determine output dimensions (prefer provided arrayDims, otherwise loop bounds)
        std::vector<std::string> outDims;
        auto itOut = arrayDims.find(output);
        if (itOut != arrayDims.end()) outDims = itOut->second;
        if (outDims.empty()) {
            for (const auto &l : analysis.loopAnalysis.nest) outDims.push_back(l.bound);
        }

        if (outDims.empty()) return "// Error: Cannot determine output dimensions for reshape\n";

        auto evalStaticCount = [](const std::vector<std::string>& dims, size_t& totalOut) -> bool {
            totalOut = 1;
            for (const auto &dstr : dims) {
                try {
                    unsigned long long v = std::stoull(dstr);
                    if (v != 0 && totalOut > std::numeric_limits<size_t>::max() / static_cast<size_t>(v)) {
                        return false;
                    }
                    totalOut *= static_cast<size_t>(v);
                } catch (...) {
                    return false;
                }
            }
            return true;
        };

        size_t outStaticCount = 0;
        const bool outAllNumeric = evalStaticCount(outDims, outStaticCount);

        std::vector<std::string> inDims;
        auto itIn = arrayDims.find(input);
        if (itIn != arrayDims.end()) inDims = itIn->second;
        size_t inStaticCount = 0;
        const bool inAllNumeric = !inDims.empty() && evalStaticCount(inDims, inStaticCount);

        // Emit header comment and flattened pointer declarations
        ss << "// Reshape: safe contiguous flattened copy\n";
        ss << "// Element type: " << m_type_info.c_type << ", SEW=" << m_sew << ", LMUL=" << lmulNorm() << "\n";
        ss << "// NOTE: Uses bounded copy count to avoid out-of-bounds on mismatched inferred sizes.\n";

        // Get flattened pointer expressions (these already include casts)
        std::string inPtrExpr = getFlattenedPtr(input, arrayDims, true);
        std::string outPtrExpr = getFlattenedPtr(output, arrayDims, false);

        // Declare runtime pointers (src is const)
        ss << "const " << m_type_info.c_type << "* __restrict src = " << inPtrExpr << ";\n";
        ss << m_type_info.c_type << "* __restrict dst = " << outPtrExpr << ";\n";

        // Compute copy count from output dimensions.
        if (outAllNumeric) {
            ss << "size_t n_elements = " << outStaticCount << ";\n";
        } else {
            ss << "size_t n_elements = 1;\n";
            for (const auto &dstr : outDims) ss << "n_elements *= (size_t)(" << dstr << ");\n";
        }

        // If both static counts are known, clamp to avoid out-of-bounds on bad shape inference.
        if (inAllNumeric) {
            ss << "if (n_elements > " << inStaticCount << ") n_elements = " << inStaticCount << ";\n";
        }
        ss << "if (n_elements == 0) return;\n";
        ss << "memmove(dst, src, n_elements * sizeof(" << m_type_info.c_type << "));\n";

        return ss.str();
    }
};

#endif // RESHAPE_GENERATOR_H