#ifndef SILU_GENERATOR_H
#define SILU_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include <map>
#include <set>
#include <string>
#include <vector>
#include <sstream>
#include <cmath>
#include <iostream>
#include <cctype>

#include "../../utils/codegen_config.h"

class SiLUGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        std::stringstream ss;

        // Guard against Disabled Operations
        if (CodegenConfig::sigmoidMode() == SigmoidMode::Skip) return "";

        // Safety Check: Ensure we have input arrays
        if (analysis.inputArrays.empty()) {
            return "// Error: SiLU operation detected but no input arrays found.\n";
        }

        std::string out = analysis.outputArray;
        std::string A = analysis.inputArrays[0];

        const auto& nest = analysis.loopAnalysis.nest;
        int d = 1;
        auto trimWhitespace = [](const std::string& s) -> std::string {
            size_t begin = 0;
            size_t end = s.size();
            while (begin < end && std::isspace((unsigned char)s[begin])) ++begin;
            while (end > begin && std::isspace((unsigned char)s[end - 1])) --end;
            return s.substr(begin, end - begin);
        };
        auto getLastDimStride = [&](const std::string& name) -> std::string {
            auto it = analysis.arrayStrides.find(name);
            if (it == analysis.arrayStrides.end() || it->second.empty()) return "1";
            return it->second.back();
        };
        auto normalizeStride = [&](const std::string& raw) -> std::string {
            std::string trimmed = trimWhitespace(raw);
            return trimmed.empty() ? "1" : trimmed;
        };
        auto isUnitStrideValue = [](const std::string& stride) {
            return stride == "1" || stride == "1.0" || stride == "1.0f";
        };
        auto strideToBytes = [&](const std::string& stride) -> std::string {
            std::string normalized = stride.empty() ? "1" : stride;
            return "(" + normalized + " * " + std::to_string(m_type_info.element_size) + ")";
        };

        std::string inputStrideElem = normalizeStride(getLastDimStride(A));
        bool inputStrided = !isUnitStrideValue(inputStrideElem);
        std::string inputStrideBytes = strideToBytes(inputStrideElem);

        std::string outputStrideElem = normalizeStride(getLastDimStride(out));
        bool outputStrided = !isUnitStrideValue(outputStrideElem);
        std::string outputStrideBytes = strideToBytes(outputStrideElem);

        // Flattening Optimization Logic
        long long flatTotal = 0;
        bool canFlatten = false;
        auto itOut = arrayDims.find(out);
        if (itOut != arrayDims.end() && !itOut->second.empty()) {
            flatTotal = 1;
            for (const auto& dim : itOut->second) {
                try {
                    flatTotal *= std::stoll(dim);
                } catch(...) {
                    canFlatten = false;
                    break;
                }
                canFlatten = true;
            }
        }

        // Generate Flattened Code if possible
        if (canFlatten) {
            smLoop(ss, d, "idx", std::to_string(flatTotal));
            line(ss, d + 1, vfloat_t() + " v_in = " + generateVle(getFlattenedPtr(A, arrayDims, true) + " + idx", "vl") + ";");
            std::string silu_func = "rvv_silu_f" + m_sew + CodegenConfig::lmul();
            line(ss, d + 1, vfloat_t() + " v_out = " + silu_func + "(v_in, vl);");
            line(ss, d + 1, generateVse(getFlattenedPtr(out, arrayDims, false) + " + idx", "v_out", "vl") + ";");
            line(ss, d, "idx_rvv += vl;");
            end(ss, d);
            return ss.str();
        }

        // Generic Fallback: Nested Loops Generation
        std::vector<std::string> dims = (itOut != arrayDims.end()) ? itOut->second : std::vector<std::string>();
        if (dims.empty()) {
             for (const auto& l : nest) dims.push_back(l.bound);
        }
        if (nest.size() == 1 && dims.size() > 1) {
            dims = {nest[0].bound};
        }
        if (dims.empty()) return "// Error: No dimensions found for loop generation\n";

        std::string fullIdx;
        // Generate outer loops
        for (size_t i = 0; i < dims.size() - 1; ++i) {
            std::string varName = (i < nest.size()) ? nest[i].var : "i" + std::to_string(i);
            loop(ss, d++, varName, dims[i]);
            fullIdx += "[" + varName + "]";
        }

        // Generate vector loop for the innermost dimension
        std::string lastVar = (dims.size() - 1 < nest.size()) ? nest[dims.size() - 1].var : "i" + std::to_string(dims.size() - 1);
        smLoop(ss, d++, lastVar, dims.back());

        // Helper to compute array indices safely
        auto replaceLoopVar = [&](std::string& text, const std::string& from, const std::string& to) -> bool {
            if (from.empty() || from == to) return false;
            bool replaced = false;
            size_t pos = 0;
            while (pos < text.size()) {
                pos = text.find(from, pos);
                if (pos == std::string::npos) break;
                bool startOk = (pos == 0) || (!std::isalnum((unsigned char)text[pos - 1]) && text[pos - 1] != '_');
                size_t endPos = pos + from.size();
                bool endOk = (endPos == text.size()) || (!std::isalnum((unsigned char)text[endPos]) && text[endPos] != '_');
                if (startOk && endOk) {
                    text.replace(pos, from.size(), to);
                    pos += to.size();
                    replaced = true;
                } else {
                    pos = endPos;
                }
            }
            return replaced;
        };
        auto getEnhancedIdx = [&](const std::string& name) -> std::string {
            std::vector<std::string> components = getAccessIdxComponents(name, analysis);
            auto it = arrayDims.find(name);

            if (it == arrayDims.end()) return "[" + lastVar + "]";

            if (components.empty()) {
                return fullIdx + "[" + lastVar + "]";
            }

            const auto& arrayShape = it->second;

            // For lower-rank arrays, handle broadcasting
            if (components.size() < dims.size()) {
                std::vector<std::string> broadcastComponents;
                size_t arrayDims = arrayShape.size();

                for (size_t i = 0; i < arrayDims; ++i) {
                    std::string varName;
                    if (i < dims.size() - 1) {
                        varName = (i < nest.size()) ? nest[i].var : "i" + std::to_string(i);
                    } else {
                        varName = lastVar;
                    }
                    broadcastComponents.push_back(varName);
                }

                std::string res;
                for (const auto& p : broadcastComponents) res += "[" + p + "]";
                return res;
            }

            // Heuristic to realign vector index
            if (components.size() == dims.size()) {
                size_t vectorPos = dims.size() - 1;
                std::string sourceVar = (vectorPos < nest.size()) ? nest[vectorPos].var : lastVar;
                replaceLoopVar(components[vectorPos], sourceVar, lastVar);
                if (components[vectorPos].find(lastVar) == std::string::npos) {
                    components[vectorPos] = lastVar;
                }
            }

            std::string res;
            for (const auto& p : components) res += "[" + p + "]";
            return res;
        };

        // Generate SiLU Instructions
        std::string aIdx = getEnhancedIdx(A);
        std::string inAccess = "&" + A + aIdx;
        std::string loadCall = inputStrided ? generateVlse(inAccess, inputStrideBytes, "vl") : generateVle(inAccess, "vl");
        line(ss, d, vfloat_t() + " v_in = " + loadCall + ";");
        std::string silu_func = "rvv_silu_f" + m_sew + CodegenConfig::lmul();
        line(ss, d, vfloat_t() + " v_out = " + silu_func + "(v_in, vl);");

        std::string yIdx = getEnhancedIdx(out);
        std::string outAccess = "&" + out + yIdx;
        std::string storeCall = outputStrided ? generateVsse(outAccess, outputStrideBytes, "v_out", "vl") : generateVse(outAccess, "v_out", "vl");
        line(ss, d, storeCall + ";");

        // Increment vector loop index
        line(ss, d, lastVar + "_rvv += vl;");

        // Close loops
        for (size_t i = 0; i < dims.size(); ++i) {
            end(ss, --d);
        }

        return ss.str();
    }
};

#endif // SILU_GENERATOR_H