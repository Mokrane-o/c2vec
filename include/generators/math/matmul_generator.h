#ifndef MATMUL_GENERATOR_H
#define MATMUL_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include "../../matchers/DetectorUtils.h"
#include <map>
#include <string>
#include <vector>
#include <sstream>
#include <set>
#include <cctype>

class MatMulGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        // Initialize type info from operation analysis
        m_data_type = determineDataType(analysis);
        m_type_info = TypeMapper::getTypeInfo(m_data_type, m_sew, m_lmul);
        
        std::stringstream ss;
        std::string out = analysis.outputArray;
        // Prefer to discover input arrays by matching their index expressions
        auto findArrayByIndexVars = [&](const std::vector<std::string>& vars) {
            for (const auto &acc : analysis.loopAnalysis.memoryAccesses) {
                if (acc.isWrite) continue;
                if (acc.arrayName.empty()) continue;
                // Only consider arrays that are known in arrayDims or have a recorded data type
                bool knownArray = (arrayDims.find(acc.arrayName) != arrayDims.end()) || (analysis.arrayDataTypes.find(acc.arrayName) != analysis.arrayDataTypes.end()) || (acc.arrayName == out);
                if (!knownArray) continue;
                bool allFound = true;
                for (const auto &v : vars) {
                    bool found = false;
                    for (const auto &idx : acc.indexExpressions) {
                        if (DetectorUtils::isVarPresent(idx, v)) { found = true; break; }
                    }
                    if (!found) { allFound = false; break; }
                }
                if (allFound) return acc.arrayName;
            }
            return std::string();
        };

        std::string A;
        std::string B;
        std::string C = "";
        // Try to find A and B from typical index patterns once loop vars known

        const auto& nest = analysis.loopAnalysis.nest;
        size_t nSize = nest.size();
        int d = 1; // Base indentation level

        // Use actual loop variables from analysis instead of hardcoded i,j,k
        // For MatMul, we need at least 3 nested loops: outer loops + 2D compute + reduction
        if (nSize < 3) {
            return "";
        }
        
        // Identify compute loops: last three loops are typically (..., row, col, reduction)
        // But be flexible - the reduction loop is the innermost one that appears in both input accesses
        size_t reductionLoopIdx = nSize - 1; // Assume innermost is reduction
        size_t rowLoopIdx = nSize - 3;
        size_t colLoopIdx = nSize - 2;
        
        // Try to detect the reduction loop by finding which loop variable appears in both A and B accesses
        // but NOT in the output access
        for (size_t i = 0; i < nSize; ++i) {
            std::string var = nest[i].var;
            bool inA = false, inB = false, inOut = false;
            for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
                if (acc.arrayName == A && !acc.isWrite) {
                    for (const auto& idx : acc.indexExpressions) {
                        if (idx.find(var) != std::string::npos) inA = true;
                    }
                }
                if (acc.arrayName == B && !acc.isWrite) {
                    for (const auto& idx : acc.indexExpressions) {
                        if (idx.find(var) != std::string::npos) inB = true;
                    }
                }
                if (acc.arrayName == out && acc.isWrite) {
                    for (const auto& idx : acc.indexExpressions) {
                        if (idx.find(var) != std::string::npos) inOut = true;
                    }
                }
            }
            if (inA && inB && !inOut) {
                reductionLoopIdx = i;
                // Assume the loops before reduction are batch/outer, and the two before that are row/col
                if (i >= 2) {
                    rowLoopIdx = i - 2;
                    colLoopIdx = i - 1;
                }
                break;
            }
        }
        
        std::string iVar = nest[rowLoopIdx].var;
        std::string jVar = nest[colLoopIdx].var; 
        std::string kVar = nest[reductionLoopIdx].var;
        std::string iB = nest[rowLoopIdx].bound.empty() ? "M" : nest[rowLoopIdx].bound;
        std::string jB = nest[colLoopIdx].bound.empty() ? "N" : nest[colLoopIdx].bound;
        std::string kB = nest[reductionLoopIdx].bound.empty() ? "K" : nest[reductionLoopIdx].bound;

        // Discover A (i,k) and B (k,j) by index variable patterns if not provided
        if (A.empty()) A = findArrayByIndexVars({iVar, kVar});
        if (B.empty()) B = findArrayByIndexVars({kVar, jVar});
        // Fallback to analysis.inputArrays if still missing
        if (A.empty() && analysis.inputArrays.size() > 0) A = analysis.inputArrays[0];
        if (B.empty() && analysis.inputArrays.size() > 1) B = analysis.inputArrays[1];
        if (!analysis.matmulC.empty()) {
            C = analysis.matmulC;
        } else {
            for (const auto& arr : analysis.inputArrays) {
                if (arr == A || arr == B) continue;
                if (arrayDims.find(arr) != arrayDims.end() || analysis.arrayDataTypes.find(arr) != analysis.arrayDataTypes.end()) {
                    C = arr;
                    break;
                }
            }
            if (C.empty()) {
                for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
                    if (acc.isWrite) continue;
                    if (acc.arrayName == A || acc.arrayName == B || acc.arrayName == out) continue;
                    if (!acc.indexExpressions.empty() && arrayDims.find(acc.arrayName) != arrayDims.end()) {
                        C = acc.arrayName;
                        break;
                    }
                }
            }
            if (C.empty()) {
                for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
                    if (acc.isWrite) continue;
                    if (acc.arrayName.empty() || acc.arrayName == A || acc.arrayName == B || acc.arrayName == out) continue;
                    if (acc.indexExpressions.empty()) continue;

                    bool usesReduction = false;
                    for (const auto& idx : acc.indexExpressions) {
                        if (DetectorUtils::isVarPresent(idx, kVar)) {
                            usesReduction = true;
                            break;
                        }
                    }
                    if (usesReduction) continue;

                    C = acc.arrayName;
                    break;
                }
            }
        }

        auto hasIndexedAccess = [&](const std::string& arrayName, bool isWrite) -> bool {
            if (arrayName.empty()) return false;
            for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
                if (acc.arrayName != arrayName) continue;
                if (acc.isWrite != isWrite) continue;
                if (!acc.indexExpressions.empty()) return true;
            }
            return false;
        };

        // Hard safety gate: if detected operands are not true indexed tensor accesses,
        // skip rewrite and keep original scalar code.
        if (A.empty() || B.empty()) return "";
        if (!hasIndexedAccess(A, false) || !hasIndexedAccess(B, false) || !hasIndexedAccess(out, true)) {
            return "";
        }

        auto hasNonUnitStrideOnVar = [&](const std::string& arrayName, const std::string& vecVar) -> bool {
            if (arrayName.empty()) return false;
            auto strideIt = analysis.arrayStrides.find(arrayName);
            if (strideIt == analysis.arrayStrides.end() || strideIt->second.empty()) return false;

            const std::vector<std::string> idxParts = getAccessIdxComponents(arrayName, analysis);
            for (size_t dim = 0; dim < idxParts.size() && dim < strideIt->second.size(); ++dim) {
                if (hasIndexVar(idxParts[dim], vecVar) && strideIt->second[dim] != "1") {
                    return true;
                }
            }
            return false;
        };

        const bool hasStridedVectorInput = hasNonUnitStrideOnVar(B, jVar) || hasNonUnitStrideOnVar(C, jVar);
        applyLmulHeuristic(jB, hasStridedVectorInput, 2);

        auto inferVectorStride = [&](const std::string& arrayName, const std::string& vectorVar) {
            if (arrayName.empty()) return std::string("1");

            std::vector<std::string> strides;
            auto strideIt = analysis.arrayStrides.find(arrayName);
            if (strideIt != analysis.arrayStrides.end() && !strideIt->second.empty()) {
                strides = strideIt->second;
            } else {
                auto dimsIt = arrayDims.find(arrayName);
                if (dimsIt != arrayDims.end() && !dimsIt->second.empty()) {
                    strides.resize(dimsIt->second.size());
                    size_t accum = 1;
                    bool valid = true;
                    for (int i = dimsIt->second.size() - 1; i >= 0; --i) {
                        strides[i] = std::to_string(accum);
                        try {
                            accum *= static_cast<size_t>(std::stoll(dimsIt->second[i]));
                        } catch (...) {
                            valid = false;
                            break;
                        }
                    }
                    if (!valid) strides.clear();
                }
            }

            if (strides.empty()) return std::string("1");

            std::vector<std::string> indices = getAccessIdxComponents(arrayName, analysis);
            size_t strideDim = 0;
            for (; strideDim < indices.size() && strideDim < strides.size(); ++strideDim) {
                if (hasIndexVar(indices[strideDim], vectorVar)) break;
            }
            return (strideDim < strides.size()) ? strides[strideDim] : std::string("1");
        };

        auto vectorLoadExpr = [&](const std::string& baseExpr, const std::string& strideVal) {
            if (strideVal == "1") {
                return generateVle(baseExpr, "vl");
            }
            return generateVlse(baseExpr, strideVal + " * " + std::to_string(m_type_info.element_size), "vl");
        };

        auto vectorStoreExpr = [&](const std::string& baseExpr, const std::string& strideVal, const std::string& valueExpr) {
            if (strideVal == "1") {
                return generateVse(baseExpr, valueExpr, "vl");
            }
            return generateVsse(baseExpr, strideVal + " * " + std::to_string(m_type_info.element_size), valueExpr, "vl");
        };

        // Generate batch/outer loops (all loops except the 3 compute loops)
        size_t numBatchLoops = (reductionLoopIdx >= 2) ? reductionLoopIdx - 2 : 0;
        for (size_t i = 0; i < numBatchLoops; ++i) {
            loop(ss, d++, nest[i].var, nest[i].bound);
        }

        std::set<std::string> declaredLoopVars;
        for (size_t i = 0; i < numBatchLoops; ++i) {
            declaredLoopVars.insert(nest[i].var);
        }
        declaredLoopVars.insert(iVar);
        declaredLoopVars.insert(jVar);
        declaredLoopVars.insert(kVar);

        auto hasUnknownLoopVar = [&](const std::string& idxExpr) {
            std::string token;
            for (size_t p = 0; p < idxExpr.size(); ++p) {
                char ch = idxExpr[p];
                if (std::isalpha((unsigned char)ch) || ch == '_') {
                    token.clear();
                    size_t q = p;
                    while (q < idxExpr.size()) {
                        char c2 = idxExpr[q];
                        if (!(std::isalnum((unsigned char)c2) || c2 == '_')) break;
                        token.push_back(c2);
                        ++q;
                    }
                    p = q - 1;
                    if (declaredLoopVars.find(token) == declaredLoopVars.end()) {
                        return true;
                    }
                }
            }
            return false;
        };

        std::string aIdx = getAccessIdx(A, analysis);
        if (aIdx.empty() || hasUnknownLoopVar(aIdx)) {
            // Fallback: assume row-major access with i,k for A (A[i][k])
            aIdx = "[" + iVar + "][" + kVar + "]";
        }
        std::string bIdx = getAccessIdx(B, analysis);
        if (bIdx.empty() || hasUnknownLoopVar(bIdx)) {
            // Fallback: assume row-major access with k,j for B (B[k][j])
            bIdx = "[" + kVar + "][" + jVar + "]";
        }
        std::string yIdx = getAccessIdx(out, analysis);
        if (yIdx.empty() || hasUnknownLoopVar(yIdx)) {
            // Fallback or repair: build output index from declared loop vars
            // to avoid emitting undeclared identifiers (e.g., o0/o1 when loops use i0/i1).
            std::stringstream yIdxBuilder;
            size_t outRank = 2;
            auto outDimsIt = arrayDims.find(out);
            if (outDimsIt != arrayDims.end() && !outDimsIt->second.empty()) {
                outRank = outDimsIt->second.size();
            }
            size_t prefixDims = (outRank > 2) ? (outRank - 2) : 0;
            size_t availableOuter = (nSize > 2) ? (nSize - 2) : 0;
            size_t useOuter = std::min(prefixDims, availableOuter);

            for (size_t i = 0; i < useOuter; ++i) {
                yIdxBuilder << "[" << nest[i].var << "]";
            }
            yIdxBuilder << "[" << iVar << "]";
            yIdxBuilder << "[" << jVar << "]";
            yIdx = yIdxBuilder.str();
        }

        if (hasUnknownLoopVar(aIdx) || hasUnknownLoopVar(bIdx) || hasUnknownLoopVar(yIdx)) {
            return "";
        }

        if (!C.empty()) {
            std::string cIdx = getAccessIdx(C, analysis);
            if (!cIdx.empty() && hasUnknownLoopVar(cIdx)) {
                return "";
            }
        }

        loop(ss, d++, iVar, iB);
        smLoop(ss, d++, jVar, jB);

        // Initialize vector accumulator using helper detection to keep code clear.
        std::string accVar, accInitRHS;
        DetectorUtils::detectAccumulatorInit(analysis.loopAnalysis, reductionLoopIdx, colLoopIdx, accVar, accInitRHS);

        if (!accInitRHS.empty() && hasUnknownLoopVar(accInitRHS)) {
            return "";
        }

        if (!accInitRHS.empty() && DetectorUtils::isNumeric(accInitRHS)) {
            line(ss, d, vfloat_t() + " v_acc = " + generateVfmv_v_f(accInitRHS, "vl") + ";");
        } else if (!accInitRHS.empty()) {
            // If RHS looks like an array/memory expression (contains '[' or '('),
            // attempt to locate the referenced array and emit a vector load.
            // Otherwise treat RHS as a scalar variable and broadcast it.
            if (accInitRHS.find('[') != std::string::npos || accInitRHS.find('(') != std::string::npos) {
                std::string foundArray;
                // If RHS contains a bracketed access like C[i][j], extract the base name directly
                size_t br = accInitRHS.find('[');
                if (br != std::string::npos) {
                    foundArray = accInitRHS.substr(0, br);
                    // trim
                    while (!foundArray.empty() && isspace((unsigned char)foundArray.back())) foundArray.pop_back();
                    while (!foundArray.empty() && isspace((unsigned char)foundArray.front())) foundArray.erase(foundArray.begin());
                } else {
                    for (const auto &acc : analysis.loopAnalysis.memoryAccesses) {
                        if (!acc.arrayName.empty() && DetectorUtils::isVarPresent(accInitRHS, acc.arrayName)) { foundArray = acc.arrayName; break; }
                    }
                }
                if (!foundArray.empty()) {
                    std::vector<std::string> arrStrides;
                    auto sIt = analysis.arrayStrides.find(foundArray);
                    if (sIt != analysis.arrayStrides.end() && !sIt->second.empty()) arrStrides = sIt->second;
                    else {
                        auto dimsIt = arrayDims.find(foundArray);
                        if (dimsIt != arrayDims.end() && !dimsIt->second.empty()) {
                            arrStrides.resize(dimsIt->second.size());
                            size_t accum = 1;
                            for (int i = dimsIt->second.size() - 1; i >= 0; --i) { arrStrides[i] = std::to_string(accum); accum *= std::stoi(dimsIt->second[i]); }
                        } else arrStrides = {"1"};
                    }
                    std::vector<std::string> arrIndices = getAccessIdxComponents(foundArray, analysis);
                    size_t strideDim = 0;
                    for (; strideDim < arrIndices.size() && strideDim < arrStrides.size(); ++strideDim) if (hasIndexVar(arrIndices[strideDim], jVar)) break;
                    std::string strideVal = (strideDim < arrStrides.size()) ? arrStrides[strideDim] : "1";
                    std::string accessIdx = getAccessIdx(foundArray, analysis);
                    line(ss, d, vfloat_t() + " v_acc = " + vectorLoadExpr("&" + foundArray + accessIdx, strideVal) + ";");
                } else {
                    // Fallback: broadcast RHS if we can't find precise array mapping
                    line(ss, d, vfloat_t() + " v_acc = " + generateVfmv_v_f(accInitRHS, "vl") + ";");
                }
            } else {
                // Simple scalar variable -> broadcast
                line(ss, d, vfloat_t() + " v_acc = " + generateVfmv_v_f(accInitRHS, "vl") + ";");
            }
        } else {
            line(ss, d, vfloat_t() + " v_acc = " + generateVfmv_v_f(getZeroValue(), "vl") + ";");
        }

        // Inner reduction loop (k)
        loop(ss, d++, kVar, kB);
        
        // Check for stride in A array
        std::string aLoad = A + aIdx;
        auto aStrideIt = analysis.arrayStrides.find(A);
        if (aStrideIt != analysis.arrayStrides.end() && aStrideIt->second.size() > 1) {
            // Determine which dimension corresponds to the reduction variable k
            std::vector<std::string> aIndices = getAccessIdxComponents(A, analysis);
            size_t strideDim = 0;
            for (; strideDim < aIndices.size(); ++strideDim) {
                if (hasIndexVar(aIndices[strideDim], kVar)) break;
            }
            // For scalar load, vlse not applicable, but address calculation handles stride
            // Could add warning if stride > 1 and not handled properly
            aLoad = A + aIdx;
        } else {
            aLoad = A + aIdx;
        }
        line(ss, d, m_type_info.c_type + " a_val = " + aLoad + ";");
        
        // Check for stride in B array
        std::string bLoad = vectorLoadExpr("&" + B + bIdx, inferVectorStride(B, jVar));

        line(ss, d, vfloat_t() + " v_b = " + bLoad + ";");
        line(ss, d, "v_acc = " + generateVfmacc_vf("v_acc", "a_val", "v_b", "vl") + ";");
        end(ss, --d);

        // GEMM: add C term after AB accumulation when present
        if (!C.empty()) {
            std::string cIdx = getAccessIdx(C, analysis);
            if (!cIdx.empty() && hasIndexVar(cIdx, jVar)) {
                line(ss, d, vfloat_t() + " v_c = " + vectorLoadExpr("&" + C + cIdx, inferVectorStride(C, jVar)) + ";");
                line(ss, d, "v_acc = " + generateVfadd("v_acc", "v_c", "vl") + ";");
            } else {
                std::string cScalar = cIdx.empty() ? (C + "[" + iVar + "]") : (C + cIdx);
                line(ss, d, "v_acc = " + generateScalarAdd("v_acc", cScalar, "vl") + ";");
            }
        }

        // Store result
        std::string storeInstr = vectorStoreExpr("&" + out + yIdx, inferVectorStride(out, jVar), "v_acc");
        line(ss, d, storeInstr + ";");
        line(ss, d-1, jVar + "_rvv += vl;"); // Manual increment for smLoop
        
        while (d > 1) end(ss, --d);
        return ss.str();
    }
};

#endif // MATMUL_GENERATOR_H
