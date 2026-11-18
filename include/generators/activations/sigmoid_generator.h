#ifndef SIGMOID_GENERATOR_H
#define SIGMOID_GENERATOR_H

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

class SigmoidGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        std::stringstream ss;

        // Guard against Disabled Operations
        if (CodegenConfig::sigmoidMode() == SigmoidMode::Skip) return "";

        // Safety Check: Ensure we have input arrays
        if (analysis.inputArrays.empty()) {
            return "// Error: Sigmoid operation detected but no input arrays found.\n";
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

        // If DetectorUtils didn't report strides, try to infer stride from memory access index expressions
        auto inferStrideFromAccess = [&](const std::string &name) -> std::string {
            for (const auto &acc : analysis.loopAnalysis.memoryAccesses) {
                if (acc.arrayName != name) continue;
                if (acc.indexExpressions.empty()) continue;
                std::string lastIdx = DetectorUtils::normalizeIndexExpr(acc.indexExpressions.back());
                // If lastIdx is a temporary variable, try to resolve assignment in loop bodies
                if (!lastIdx.empty() && lastIdx.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == std::string::npos) {
                    // scan loop body statements for assignments
                    for (const auto &loop : analysis.loopAnalysis.nest) {
                        for (const auto &stmt : loop.bodyStatements) {
                            std::string s = trimWhitespace(stmt);
                            if (s.empty()) continue;
                            if (s.back() == ';') s.pop_back();
                            size_t eq = s.find('=');
                            if (eq == std::string::npos) continue;
                            std::string lhs = trimWhitespace(s.substr(0, eq));
                            size_t pos = lhs.find_last_of(' ');
                            std::string var = (pos == std::string::npos) ? lhs : lhs.substr(pos + 1);
                            if (var == lastIdx) {
                                lastIdx = DetectorUtils::normalizeIndexExpr(trimWhitespace(s.substr(eq + 1)));
                                break;
                            }
                        }
                    }
                }

                // look for pattern var * CONST or CONST * var
                for (const auto &loop : analysis.loopAnalysis.nest) {
                    const std::string &var = loop.var;
                    size_t p = lastIdx.find(var);
                    if (p == std::string::npos) continue;
                    // check right side (var * CONST)
                    size_t r = p + var.size();
                    while (r < lastIdx.size() && (isspace((unsigned char)lastIdx[r]) || lastIdx[r] == ')')) ++r;
                    if (r < lastIdx.size() && lastIdx[r] == '*') {
                        ++r; while (r < lastIdx.size() && isspace((unsigned char)lastIdx[r])) ++r;
                        size_t numStart = r; size_t numEnd = r;
                        while (numEnd < lastIdx.size() && (isdigit((unsigned char)lastIdx[numEnd]) || lastIdx[numEnd]=='.')) ++numEnd;
                        if (numEnd > numStart) return lastIdx.substr(numStart, numEnd - numStart);
                    }
                    // check left side (CONST * var)
                    size_t l = p;
                    while (l > 0 && (isspace((unsigned char)lastIdx[l-1]) || lastIdx[l-1] == '(')) --l;
                    size_t numEnd = l; size_t numStart = l;
                    while (numStart > 0 && (isdigit((unsigned char)lastIdx[numStart-1]) || lastIdx[numStart-1]=='.')) --numStart;
                    if (numStart < numEnd) return lastIdx.substr(numStart, numEnd - numStart);
                }
            }
            return std::string("1");
        };

        if (!inputStrided) {
            std::string s = inferStrideFromAccess(A);
            if (s != "1") {
                inputStrided = true;
                inputStrideElem = s;
                inputStrideBytes = strideToBytes(inputStrideElem);
            }
        }
        if (!outputStrided) {
            std::string s = inferStrideFromAccess(out);
            if (s != "1") {
                outputStrided = true;
                outputStrideElem = s;
                outputStrideBytes = strideToBytes(outputStrideElem);
            }
        }
        // If still not found, scan loop body statements for explicit array subscripts like name[...][...][phys]
        auto scanBodyForLastIndex = [&](const std::string &name) -> std::string {
            for (const auto &loop : analysis.loopAnalysis.nest) {
                for (const auto &stmt : loop.bodyStatements) {
                    size_t p = stmt.find(name + "[");
                    if (p == std::string::npos) continue;
                    // parse bracket groups to extract last index expression
                    size_t i = p + name.size();
                    std::vector<std::string> indices;
                    while (i < stmt.size()) {
                        size_t lb = stmt.find('[', i);
                        if (lb == std::string::npos) break;
                        size_t rb = lb + 1;
                        int depth = 1;
                        while (rb < stmt.size() && depth > 0) {
                            if (stmt[rb] == '[') ++depth;
                            else if (stmt[rb] == ']') --depth;
                            ++rb;
                        }
                        if (depth != 0) break;
                        std::string inside = stmt.substr(lb + 1, rb - lb - 2 + 1);
                        indices.push_back(DetectorUtils::normalizeIndexExpr(inside));
                        i = rb;
                    }
                    if (!indices.empty()) {
                        std::string lastIdx = indices.back();
                        // resolve temporary if needed
                        if (!lastIdx.empty() && lastIdx.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") == std::string::npos) {
                            for (const auto &loop2 : analysis.loopAnalysis.nest) {
                                for (const auto &s2 : loop2.bodyStatements) {
                                    std::string t = trimWhitespace(s2);
                                    if (t.empty()) continue;
                                    if (t.back() == ';') t.pop_back();
                                    size_t eq = t.find('=');
                                    if (eq == std::string::npos) continue;
                                    std::string lhs = trimWhitespace(t.substr(0, eq));
                                    size_t pos = lhs.find_last_of(' ');
                                    std::string var = (pos == std::string::npos) ? lhs : lhs.substr(pos + 1);
                                    if (var == lastIdx) {
                                        lastIdx = DetectorUtils::normalizeIndexExpr(trimWhitespace(t.substr(eq + 1)));
                                        break;
                                    }
                                }
                            }
                        }
                        // check multiplicative pattern
                        for (const auto &loop2 : analysis.loopAnalysis.nest) {
                            const std::string &var = loop2.var;
                            size_t pos = lastIdx.find(var);
                            if (pos == std::string::npos) continue;
                            size_t r = pos + var.size();
                            while (r < lastIdx.size() && (isspace((unsigned char)lastIdx[r]) || lastIdx[r] == ')')) ++r;
                            if (r < lastIdx.size() && lastIdx[r] == '*') {
                                ++r; while (r < lastIdx.size() && isspace((unsigned char)lastIdx[r])) ++r;
                                size_t numStart = r; size_t numEnd = r;
                                while (numEnd < lastIdx.size() && (isdigit((unsigned char)lastIdx[numEnd]) || lastIdx[numEnd]=='.')) ++numEnd;
                                if (numEnd > numStart) return lastIdx.substr(numStart, numEnd - numStart);
                            }
                        }
                    }
                }
            }
            return std::string("1");
        };

        if (!inputStrided) {
            std::string s = scanBodyForLastIndex(A);
            if (s != "1") {
                inputStrided = true;
                inputStrideElem = s;
                inputStrideBytes = strideToBytes(inputStrideElem);
            }
        }
        if (!outputStrided) {
            std::string s = scanBodyForLastIndex(out);
            if (s != "1") {
                outputStrided = true;
                outputStrideElem = s;
                outputStrideBytes = strideToBytes(outputStrideElem);
            }
        }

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
        if (canFlatten && !inputStrided && !outputStrided) {
            smLoop(ss, d, "idx", std::to_string(flatTotal));
            line(ss, d + 1, vfloat_t() + " v_in = " + generateVle(getFlattenedPtr(A, arrayDims, true) + " + idx", "vl") + ";");
            std::string sigmoid_func = "rvv_sigmoid_f" + m_sew + CodegenConfig::lmul();
            line(ss, d + 1, vfloat_t() + " v_out = " + sigmoid_func + "(v_in, vl);");
            line(ss, d + 1, generateVse(getFlattenedPtr(out, arrayDims, false) + " + idx", "v_out", "vl") + ";");
            line(ss, d, "idx_rvv += vl;");
            end(ss, d);
            return ss.str();
        }

        // Generic Fallback: Nested Loops Generation
        std::vector<std::string> dims;
        if (!nest.empty()) {
            for (const auto& l : nest) dims.push_back(l.bound);
        } else if (itOut != arrayDims.end()) {
            dims = itOut->second;
        }
        if (nest.size() == 1 && dims.size() > 1) {
            dims = {nest[0].bound};
        }
        // If still not detected, infer stride from declared physical dimension vs loop bound
        auto inferFromDeclaredDim = [&](const std::string &name, std::string &strideOut) -> bool {
            auto itArr = arrayDims.find(name);
            if (itArr == arrayDims.end()) return false;
            if (itArr->second.empty() || dims.empty()) return false;
            const std::string &physLast = itArr->second.back();
            const std::string &logicLast = dims.back();
            try {
                long long p = std::stoll(physLast);
                long long l = std::stoll(logicLast);
                if (p > 0 && l > 0 && (p % l) == 0) {
                    long long s = p / l;
                    strideOut = std::to_string(s);
                    return true;
                }
            } catch(...) {}
            return false;
        };

        if (!inputStrided) {
            std::string s;
            if (inferFromDeclaredDim(A, s)) {
                inputStrided = true;
                inputStrideElem = s;
                inputStrideBytes = strideToBytes(inputStrideElem);
            }
        }
        if (!outputStrided) {
            std::string s;
            if (inferFromDeclaredDim(out, s)) {
                outputStrided = true;
                outputStrideElem = s;
                outputStrideBytes = strideToBytes(outputStrideElem);
            }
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

        // For strided loads/stores, base pointer must be at the physical element for logical index
        // e.g., logical i4 with stride 2 => base uses [i4 * 2], while vlse/vsse stride stays (2 * elem_size)
        auto applyPhysicalBaseIndex = [&](const std::string& idxExpr, const std::string& strideExpr) -> std::string {
            if (isUnitStrideValue(strideExpr)) return idxExpr;
            size_t lb = idxExpr.rfind('[');
            size_t rb = idxExpr.rfind(']');
            if (lb == std::string::npos || rb == std::string::npos || rb <= lb + 1) return idxExpr;

            std::string inner = trimWhitespace(idxExpr.substr(lb + 1, rb - lb - 1));
            if (inner.empty()) return idxExpr;
            // Avoid double scaling if expression already contains multiplication
            if (inner.find('*') != std::string::npos) return idxExpr;
            // Only scale when this innermost index is driven by current vector loop variable
            if (inner.find(lastVar) == std::string::npos) return idxExpr;

            std::string scaled = "(" + inner + " * (" + strideExpr + "))";
            std::string outExpr = idxExpr;
            outExpr.replace(lb + 1, rb - lb - 1, scaled);
            return outExpr;
        };

        // Generate Sigmoid Instructions
        std::string aIdx = getEnhancedIdx(A);
        if (inputStrided) {
            aIdx = applyPhysicalBaseIndex(aIdx, inputStrideElem);
        }
        std::string inAccess = "&" + A + aIdx;
        std::string loadCall = inputStrided ? generateVlse(inAccess, inputStrideBytes, "vl") : generateVle(inAccess, "vl");
        line(ss, d, vfloat_t() + " v_in = " + loadCall + ";");
        std::string sigmoid_func = "rvv_sigmoid_f" + m_sew + CodegenConfig::lmul();
        line(ss, d, vfloat_t() + " v_out = " + sigmoid_func + "(v_in, vl);");

        std::string yIdx = getEnhancedIdx(out);
        if (outputStrided) {
            yIdx = applyPhysicalBaseIndex(yIdx, outputStrideElem);
        }
        std::string outAccess = "&" + out + yIdx;
        std::string storeCall = outputStrided ? generateVsse(outAccess, outputStrideBytes, "v_out", "vl") : generateVse(outAccess, "v_out", "vl");
        line(ss, d, storeCall + ";");

        // Increment vector loop
        line(ss, d, lastVar + "_rvv += vl;");

        // Close loops
        for (size_t i = 0; i < dims.size(); ++i) {
            end(ss, --d);
        }

        return ss.str();
    }
};

#endif // SIGMOID_GENERATOR_H