#ifndef SOFTMAX_GENERATOR_H
#define SOFTMAX_GENERATOR_H

#include "../core/vector_generator.h"
#include <sstream>

class SoftmaxGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis, const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        const auto& nest = analysis.loopAnalysis.nest;
        if (nest.size() < 2) return "";
        std::stringstream ss;
        std::string out = analysis.outputArray, in = analysis.inputArrays.empty() ? "x" : analysis.inputArrays[0];
        
        // Intelligently detect softmax axis from loop structure and memory access patterns
        size_t softmaxAxis = detectSoftmaxAxis(analysis, arrayDims);
        
        // Adjust axis if it's out of bounds
        if (softmaxAxis >= nest.size()) softmaxAxis = nest.size() - 1;
        
        const auto& inner = nest[softmaxAxis];
        std::string iV = inner.var, iB = inner.bound.empty() ? "N" : inner.bound, baseIdx;
        
        // Build base index from loops before the softmax axis
        for (size_t i = 0; i < softmaxAxis; i++) {
            if (!nest[i].var.empty()) baseIdx += "[" + nest[i].var + "]";
        }

        int d = 1;
        // Outer loops (before softmax axis)
        for (size_t i = 0; i < softmaxAxis; i++) {
            loop(ss, d++, nest[i].var, nest[i].bound.empty() ? "1" : nest[i].bound);
        }
        
        line(ss, d, m_type_info.c_type + " row_max = " + getNegativeInfinity() + ";");
        smLoop(ss, d++, iV, iB);
        line(ss, d, vfloat_t() + " v = " + generateVle("&" + in + baseIdx + "[" + iV + "]", "vl") + ";");
        line(ss, d, vfloat_t() + " vm = " + generateVfmv_v_f("row_max", "vl") + ";\n        row_max = " + generateVfmv_f_s(generateVfredmax("v", "vm", "vl")) + ";");
        line(ss, d, iV + "_rvv += vl;"); end(ss, --d);

        line(ss, d, m_type_info.c_type + " row_sum = " + getZeroValue() + ";");
        smLoop(ss, d++, iV, iB);
        line(ss, d, vfloat_t() + " v = rvv_exp_" + getTypeSuffix() + "(" + generateVfsub_vf(generateVle("&" + in + baseIdx + "[" + iV + "]", "vl"), "row_max", "vl") + ", vl);");
        line(ss, d, generateVse("&" + out + baseIdx + "[" + iV + "]", "v", "vl") + ";");
        line(ss, d, vfloat_t() + " vs = " + generateVfmv_v_f("row_sum", "vl") + ";\n        row_sum = " + generateVfmv_f_s(generateVfredusum("v", "vs", "vl")) + ";");
        line(ss, d, iV + "_rvv += vl;"); end(ss, --d);

        smLoop(ss, d++, iV, iB);
        line(ss, d, generateVse("&" + out + baseIdx + "[" + iV + "]", generateVfdiv_vf(generateVle("&" + out + baseIdx + "[" + iV + "]", "vl"), "row_sum", "vl"), "vl") + ";");
        line(ss, d, iV + "_rvv += vl;"); end(ss, --d);

        while (d > 1) end(ss, --d);
        return ss.str();
    }

private:
    /**
     * @brief Intelligently detect the softmax axis from loop structure and memory access patterns
     * 
     * Analyzes the loop nesting and memory access patterns to determine which axis
     * is being reduced/normalized in the softmax operation. This replaces the hardcoded
     * default axis assumption with intelligent detection.
     */
    size_t detectSoftmaxAxis(const OperationAnalysis &analysis, const std::map<std::string, std::vector<std::string>> &arrayDims) {
        const auto& nest = analysis.loopAnalysis.nest;
        
        // First, try to use explicitly configured axis if available
        try {
            size_t configuredAxis = std::stoul(analysis.softmaxAxis);
            if (configuredAxis < nest.size()) return configuredAxis;
        } catch(...) {}
        
        // Analyze memory access patterns to detect reduction axis
        // Softmax typically reduces along one axis while preserving others
        std::map<std::string, int> loopVarUsage;
        
        // Count how many times each loop variable appears in memory accesses
        for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
            for (const auto& idxExpr : acc.indexExpressions) {
                for (size_t i = 0; i < nest.size(); ++i) {
                    const std::string& var = nest[i].var;
                    if (idxExpr.find(var) != std::string::npos) {
                        loopVarUsage[var]++;
                    }
                }
            }
        }
        
        // The softmax axis is typically the one that appears most frequently
        // in reduction operations (like finding max and sum)
        std::string mostUsedVar;
        int maxUsage = 0;
        for (const auto& pair : loopVarUsage) {
            if (pair.second > maxUsage) {
                maxUsage = pair.second;
                mostUsedVar = pair.first;
            }
        }
        
        // Find the axis corresponding to this variable
        for (size_t i = 0; i < nest.size(); ++i) {
            if (nest[i].var == mostUsedVar) {
                return i;
            }
        }
        
        // Fallback: analyze array dimensions to infer axis
        // For typical neural network tensors [batch, channels, height, width],
        // softmax is usually applied along the channels axis (axis 1)
        auto it = arrayDims.find(analysis.outputArray);
        if (it != arrayDims.end() && it->second.size() >= 4) {
            // For 4D tensors, assume axis 1 (channels) is the softmax axis
            return 1;
        }
        
        // Final fallback: use the second-to-last axis (common for feature maps)
        return nest.size() >= 2 ? nest.size() - 2 : 0;
    }
};

#endif
