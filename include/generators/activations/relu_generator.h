#ifndef RELU_GENERATOR_H
#define RELU_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include <map>
#include <set>
#include <string>
#include <vector>
#include <sstream>
#include <cmath>
#include <iostream>

#include "../../utils/codegen_config.h"

class ReLUGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        std::stringstream ss;

        // Safety Check: Ensure we have input arrays
        if (analysis.inputArrays.empty()) {
            return "// Error: ReLU operation detected but no input arrays found.\n";
        }

        std::string out = analysis.outputArray;
        std::string A = analysis.inputArrays[0];

        const auto& nest = analysis.loopAnalysis.nest;
        int d = 1;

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
            line(ss, d + 1, vfloat_t() + " v_out = " + generateVfmax_vf("v_in", getZeroValue(), "vl") + ";");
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

                if (vectorPos < arrayShape.size()) {
                    try {
                        bool isBroadcast = (arrayShape[vectorPos] == "1");
                        if (!isBroadcast && components[vectorPos].find(lastVar) == std::string::npos) {
                            components[vectorPos] = lastVar;
                        }
                    } catch (...) {
                        if (arrayShape[vectorPos] != "1" && components[vectorPos].find(lastVar) == std::string::npos) {
                            components[vectorPos] = lastVar;
                        }
                    }
                } else {
                     if (components[vectorPos].find(lastVar) == std::string::npos) {
                        components[vectorPos] = lastVar;
                     }
                }
            }

            std::string res;
            for (const auto& p : components) res += "[" + p + "]";
            return res;
        };

        // Generate ReLU Instructions
        std::string aIdx = getEnhancedIdx(A);
        line(ss, d, vfloat_t() + " v_in = " + generateVle("&" + A + aIdx, "vl") + ";");
        line(ss, d, vfloat_t() + " v_out = " + generateVfmax_vf("v_in", getZeroValue(), "vl") + ";");

        std::string yIdx = getEnhancedIdx(out);
        line(ss, d, generateVse("&" + out + yIdx, "v_out", "vl") + ";");

        // Increment vector loop index
        line(ss, d, lastVar + "_rvv += vl;");

        // Close loops
        for (size_t i = 0; i < dims.size(); ++i) {
            end(ss, --d);
        }

        return ss.str();
    }
};

#endif // RELU_GENERATOR_H