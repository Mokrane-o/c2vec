#ifndef SLICE_GENERATOR_H
#define SLICE_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include <map>
#include <string>
#include <vector>
#include <sstream>
#include <regex>
#include <stdexcept>
#include <cstddef>
#include <set>

class SliceGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        // Keep original scalar Slice for complex loop forms (e.g. dual loop counters)
        // to avoid incorrect rewrites; simple canonical loops are still vectorized.
        if (!isSafeSliceRewrite(analysis)) {
            return "";
        }
        try {
            return generateOptimalSlice(analysis, arrayDims);
        } catch (const std::exception &e) {
            std::stringstream ss;
            ss << "// Error in SliceGenerator: " << e.what() << "\n";
            ss << generateScalarFallback(analysis, arrayDims);
            return ss.str();
        }
    }

private:
    enum SliceStrategy { FLATTEN_CONTIGUOUS, AFFINE_INDEXING, SCALAR_FALLBACK };

    static std::string stripSpaces(const std::string &s) {
        std::string out;
        out.reserve(s.size());
        for (char c : s) {
            if (c != ' ' && c != '\t' && c != '\n' && c != '\r') out.push_back(c);
        }
        return out;
    }

    bool isUnitStep(const LoopPatternAnalysis::LoopInfo &loop) const {
        const std::string step = stripSpaces(loop.step);
        return step == (loop.var + "++") ||
               step == ("++" + loop.var) ||
               step == (loop.var + "+=1") ||
               step == (loop.var + "=" + loop.var + "+1");
    }

    bool isZeroInit(const LoopPatternAnalysis::LoopInfo &loop) const {
        const std::string init = stripSpaces(loop.init);
        return init.empty() || init == "0" || init == "0u" || init == "0U";
    }

    bool indexUsesOnlyLoopVars(const std::string &expr,
                               const std::set<std::string> &loopVars) const {
        static const std::set<std::string> kIgnored = {
            "size_t", "ptrdiff_t", "unsigned", "int", "long", "short",
            "uint32_t", "uint64_t", "float", "double"
        };

        std::regex ident(R"([A-Za-z_][A-Za-z0-9_]*)");
        auto begin = std::sregex_iterator(expr.begin(), expr.end(), ident);
        auto end = std::sregex_iterator();
        for (auto it = begin; it != end; ++it) {
            const std::string tok = it->str();
            if (loopVars.count(tok) || kIgnored.count(tok)) continue;
            return false;
        }
        return true;
    }

    bool isSafeSliceRewrite(const OperationAnalysis &analysis) const {
        const auto &nest = analysis.loopAnalysis.nest;
        if (nest.empty()) return false;

        std::set<std::string> loopVars;
        for (const auto &loop : nest) {
            if (loop.var.empty()) return false;
            // Multiple init vars in a for-header are encoded as synthetic declarations
            // like "int32_t o1 = 0" in bodyStatements; treat those as unsafe.
            for (const auto &stmt : loop.bodyStatements) {
                if (stmt.rfind("int32_t ", 0) == 0) return false;
            }
            if (!isZeroInit(loop)) return false;
            if (!isUnitStep(loop)) return false;
            loopVars.insert(loop.var);
        }

        for (const auto &memAcc : analysis.loopAnalysis.memoryAccesses) {
            for (const auto &idxExpr : memAcc.indexExpressions) {
                if (!indexUsesOnlyLoopVars(idxExpr, loopVars)) return false;
            }
        }

        return true;
    }

    // Convert per-dimension coeff map (var->coeff, empty var = constant)
    // into a linear expression string like "(2 * i) + (3 * j) + 5".
    // Sanitize variable names to avoid collisions with libc functions
    std::string coeffMapToExpr(const std::map<std::string, std::string> &coeffMap,
                               const std::vector<LoopPatternAnalysis::LoopInfo> &nest) const {
        if (coeffMap.empty()) return "0";
        std::vector<std::string> terms;
        for (const auto &entry : coeffMap) {
            const std::string &var = entry.first;
            const std::string &coeff = entry.second;
            if (var.empty()) {
                terms.push_back("(" + coeff + ")");
            } else {
                // Only include variables that are actual loop variables
                // Skip computed local variables like "index" that aren't in the loop nest
                if (!isDeclaredLoopVariable(var, nest)) {
                    continue;  // Skip undeclared variables
                }
                // Sanitize variable name to avoid collisions with libc functions (e.g., "index")
                std::string safeName = sanitizeVariableName(var);
                terms.push_back("(" + coeff + " * " + safeName + ")");
            }
        }
        std::string out;
        for (size_t i = 0; i < terms.size(); ++i) {
            if (i) out += " + ";
            out += terms[i];
        }
        return out.empty() ? std::string("0") : out;
    }

    // Compute product of dims[start..end]
    std::string productOfDims(const std::vector<std::string> &dims, size_t start) const {
        if (start >= dims.size()) return "1";
        std::stringstream ss;
        for (size_t i = start; i < dims.size(); ++i) {
            if (i != start) ss << " * ";
            ss << "(" << dims[i] << ")";
        }
        return ss.str();
    }

    std::string sanitizeOffsetExpr(std::string expr) const {
        expr = std::regex_replace(expr, std::regex(R"(\(ptrdiff_t\))"), "");
        return expr;
    }

    // Check if variable name is actually a declared loop variable in the nest
    bool isDeclaredLoopVariable(const std::string &varName,
                                const std::vector<LoopPatternAnalysis::LoopInfo> &nest) const {
        for (const auto &loop : nest) {
            if (loop.var == varName) return true;
        }
        return false;
    }

    // Build flattened offset expression; prefer indexCoeffs when present
    // Sanitize variable names to avoid collisions with libc functions
    std::string buildFlattenedOffset(const std::string &arrayName,
                                     const LoopPatternAnalysis::MemoryAccess &memAcc,
                                     const OperationAnalysis &analysis,
                                     const std::map<std::string, std::vector<std::string>> &arrayDims) const {
        std::vector<std::string> dims;
        auto it = arrayDims.find(arrayName);
        if (it != arrayDims.end()) dims = it->second;

        if (!memAcc.indexCoeffs.empty()) {
            std::vector<std::string> terms;
            for (size_t d = 0; d < memAcc.indexCoeffs.size(); ++d) {
                const auto &coeffMap = memAcc.indexCoeffs[d];
                // Build expression with sanitized variable names, skipping undeclared ones
                if (coeffMap.empty()) continue;
                std::vector<std::string> dimTerms;
                for (const auto &entry : coeffMap) {
                    const std::string &var = entry.first;
                    const std::string &coeff = entry.second;
                    if (var.empty()) {
                        dimTerms.push_back("(" + coeff + ")");
                    } else {
                        // Only include variables that are actual loop variables
                        if (!isDeclaredLoopVariable(var, analysis.loopAnalysis.nest)) {
                            continue;  // Skip undeclared variables
                        }
                        std::string safeName = sanitizeVariableName(var);
                        dimTerms.push_back("(" + coeff + " * " + safeName + ")");
                    }
                }
                std::string dimExpr;
                for (size_t i = 0; i < dimTerms.size(); ++i) {
                    if (i) dimExpr += " + ";
                    dimExpr += dimTerms[i];
                }
                if (dimExpr.empty() || dimExpr == "0") continue;
                if (!dims.empty() && d + 1 < dims.size()) {
                    std::string stride = productOfDims(dims, d + 1);
                    terms.push_back("(size_t)(" + dimExpr + ") * (size_t)(" + stride + ")");
                } else {
                    terms.push_back("(" + dimExpr + ")");
                }
            }
            if (terms.empty()) return "0";
            std::stringstream ss;
            for (size_t i = 0; i < terms.size(); ++i) {
                if (i) ss << " + ";
                ss << terms[i];
            }
            return ss.str();
        }

        if (!memAcc.indexExpressions.empty()) {
            std::stringstream ss;
            for (size_t d = 0; d < memAcc.indexExpressions.size(); ++d) {
                if (d) ss << " + ";
                ss << "(" << memAcc.indexExpressions[d] << ")";
                if (!dims.empty() && d + 1 < dims.size()) ss << " * (" << productOfDims(dims, d + 1) << ")";
            }
            return ss.str();
        }

        return "0";
    }

    int detectInnerStride(const LoopPatternAnalysis::MemoryAccess &memAcc,
                          const std::vector<LoopPatternAnalysis::LoopInfo> &nest) const {
        if (nest.empty() || memAcc.indexCoeffs.empty()) return 1;
        const std::string &innerVar = nest.back().var;
        const auto &innerMap = memAcc.indexCoeffs.back();
        auto it = innerMap.find(innerVar);
        if (it == innerMap.end()) return 1;
        try { return std::stoi(it->second); } catch (...) { return 1; }
    }

    // Detect stride at arbitrary dimension 'dim'
    int detectStrideAtDim(const LoopPatternAnalysis::MemoryAccess &memAcc,
                           const std::vector<LoopPatternAnalysis::LoopInfo> &nest,
                           size_t dim) const {
        if (nest.empty() || memAcc.indexCoeffs.size() <= dim) return 1;
        const std::string &var = nest[dim].var;
        const auto &mapAt = memAcc.indexCoeffs[dim];
        auto it = mapAt.find(var);
        if (it == mapAt.end()) return 1;
        try { return std::stoi(it->second); } catch (...) { return 1; }
    }

    // Find a contiguous axis (same across all memory accesses) to vectorize.
    // Returns SIZE_MAX if none found.
    size_t findContiguousAxis(const OperationAnalysis &analysis) const {
        const auto &nest = analysis.loopAnalysis.nest;
        if (nest.empty()) return SIZE_MAX;
        size_t dims = nest.size();

        for (size_t axis = 0; axis < dims; ++axis) {
            bool okAll = true;
            for (const auto &memAcc : analysis.loopAnalysis.memoryAccesses) {
                if (memAcc.indexExpressions.size() <= axis) { okAll = false; break; }
                const std::string &expr = memAcc.indexExpressions[axis];
                if (!hasIndexVar(expr, nest[axis].var)) { okAll = false; break; }
                // require simple expression (no arithmetic) or explicit coeff 1
                if (expr.find('+') != std::string::npos || expr.find('-') != std::string::npos ||
                    expr.find('*') != std::string::npos || expr.find('/') != std::string::npos) {
                    // if coeff info exists, allow if stride==1
                    if (detectStrideAtDim(memAcc, nest, axis) != 1) { okAll = false; break; }
                }
            }
            if (okAll) return axis;
        }
        return SIZE_MAX;
    }

    bool isContiguousAccess(const LoopPatternAnalysis::MemoryAccess &memAcc,
                            const std::vector<LoopPatternAnalysis::LoopInfo> &nest,
                            const std::map<std::string, std::vector<std::string>> &arrayDims) const {
        if (nest.empty() || memAcc.indexExpressions.empty()) return false;
        const std::string &innerVar = nest.back().var;
        const std::string &lastIdx = memAcc.indexExpressions.back();
        if (!hasIndexVar(lastIdx, innerVar)) return false;
        if (detectInnerStride(memAcc, nest) != 1) return false;
        for (size_t d = 0; d + 1 < memAcc.indexExpressions.size() && d < nest.size(); ++d) {
            const std::string &idx = memAcc.indexExpressions[d];
            const std::string &expected = nest[d].var;
            if (!hasIndexVar(idx, expected) && idx.find(expected) == std::string::npos) return false;
        }
        return true;
    }

    SliceStrategy selectStrategy(const OperationAnalysis &analysis,
                                 const std::map<std::string, std::vector<std::string>> &arrayDims) const {
        if (analysis.loopAnalysis.nest.empty()) return SCALAR_FALLBACK;
        bool allContiguous = true;
        bool hasCoeffs = false;
        bool nonUnitStride = false;
        for (const auto &memAcc : analysis.loopAnalysis.memoryAccesses) {
            if (!isContiguousAccess(memAcc, analysis.loopAnalysis.nest, arrayDims)) allContiguous = false;
            if (!memAcc.indexCoeffs.empty()) hasCoeffs = true;
            if (detectInnerStride(memAcc, analysis.loopAnalysis.nest) != 1) nonUnitStride = true;
        }
        if (allContiguous && !nonUnitStride) return FLATTEN_CONTIGUOUS;
        // Use AFFINE_INDEXING for coefficient-based access, even with strided patterns
        if (hasCoeffs) return AFFINE_INDEXING;
        return SCALAR_FALLBACK;
    }

    std::string strategyName(SliceStrategy s) const {
        switch (s) {
            case FLATTEN_CONTIGUOUS: return "Flatten (contiguous)";
            case AFFINE_INDEXING: return "Affine (coeff-based)";
            case SCALAR_FALLBACK: return "Scalar fallback";
            default: return "Unknown";
        }
    }

    std::string generateOptimalSlice(const OperationAnalysis &analysis,
                                     const std::map<std::string, std::vector<std::string>> &arrayDims) {
        if (analysis.inputArrays.empty() || analysis.outputArray.empty()) return "// Error: missing input/output arrays\n";
        const auto &nest = analysis.loopAnalysis.nest;
        if (nest.empty()) return "// Error: no loops\n";
        SliceStrategy strat = selectStrategy(analysis, arrayDims);
        std::stringstream ss;
        ss << "// RVV Vectorized Slice Operation\n";
        ss << "// Strategy: " << strategyName(strat) << "\n";
        
        // Debug: print indexCoeffs info
        bool hasCoeffs = false;
        for (const auto &m : analysis.loopAnalysis.memoryAccesses) {
            if (!m.indexCoeffs.empty()) {
                hasCoeffs = true;
                break;
            }
        }
        ss << "// Has coefficients: " << (hasCoeffs ? "yes" : "no") << "\n";
        ss << "// Num arrays: " << analysis.inputArrays.size() << " in, " << analysis.outputArray.length() << " out\n";
        ss << "// Num memory accesses: " << analysis.loopAnalysis.memoryAccesses.size() << "\n\n";
        
        switch (strat) {
            case FLATTEN_CONTIGUOUS: ss << generateFlattenedSlice(analysis, arrayDims); break;
            case AFFINE_INDEXING: ss << generateAffineSlice(analysis, arrayDims); break;
            case SCALAR_FALLBACK: default: ss << generateScalarFallback(analysis, arrayDims); break;
        }
        return ss.str();
    }

    std::string generateFlattenedSlice(const OperationAnalysis &analysis,
                                       const std::map<std::string, std::vector<std::string>> &arrayDims) {
        const auto &nest = analysis.loopAnalysis.nest;
        const std::string input = analysis.inputArrays[0];
        const std::string output = analysis.outputArray;
        std::string total = "1";
        for (const auto &L : nest) total = "(" + total + ") * (" + L.bound + ")";
        std::stringstream ss;
        ss << "// Flattened contiguous vectorization across " << nest.size() << " dims\n";
        ss << "size_t n_elements = " << total << ";\n";
        std::string inBase = getFlattenedPtr(input, arrayDims, true) + " + 0";
        std::string outBase = getFlattenedPtr(output, arrayDims, false) + " + 0";
        ss << "for (size_t idx_rvv = 0; idx_rvv < n_elements; ) {\n";
        ss << "    size_t vl = " << generateVsetvl("n_elements - idx_rvv") << ";\n";
        ss << "    " << vfloat_t() << " v_data = " << generateVle(inBase + " + idx_rvv", "vl") << ";\n";
        ss << "    " << generateVse(outBase + " + idx_rvv", "v_data", "vl") << ";\n";
        ss << "    idx_rvv += vl;\n";
        ss << "}\n";
        return ss.str();
    }

    std::string generateAffineSlice(const OperationAnalysis &analysis,
                                    const std::map<std::string, std::vector<std::string>> &arrayDims) {
        const auto &nest = analysis.loopAnalysis.nest;
        const std::string input = analysis.inputArrays[0];
        const std::string output = analysis.outputArray;
        const LoopPatternAnalysis::MemoryAccess *inAcc = nullptr, *outAcc = nullptr;
        for (const auto &m : analysis.loopAnalysis.memoryAccesses) {
            if (m.arrayName == input) inAcc = &m;
            if (m.arrayName == output) outAcc = &m;
        }
        if (!inAcc || !outAcc) return "// Error: missing mem access info for affine strategy\n";
        std::stringstream ss;
        ss << "// Affine-indexed vectorization (flattened offsets)\n";
        int d = 1;
        // Try to find a contiguous axis to vectorize; if found, perform loop interchange
        size_t vecAxis = findContiguousAxis(analysis);
        size_t n = nest.size();
        std::string vecVar;
        if (vecAxis == SIZE_MAX) {
            // no special axis: vectorize the innermost as before
            for (size_t i = 0; i + 1 < n; ++i) {
                std::string loopVarName = sanitizeVariableName(nest[i].var);
                loop(ss, d++, loopVarName, nest[i].bound);
            }
            const auto &inner = nest.back();
            vecVar = sanitizeVariableName(inner.var);
            smLoopNoAlias(ss, d++, vecVar, inner.bound);
        } else {
            // Emit loops for all dims except the vectorized axis, leaving vector axis innermost
            for (size_t i = 0; i < n; ++i) {
                if (i == vecAxis) continue;
                std::string loopVarName = sanitizeVariableName(nest[i].var);
                loop(ss, d++, loopVarName, nest[i].bound);
            }
            // Now vectorize the chosen axis
            vecVar = sanitizeVariableName(nest[vecAxis].var);
            smLoopNoAlias(ss, d++, vecVar, nest[vecAxis].bound);
        }

        // Compute strides by analyzing the vectorized variable's impact across all dimensions
        int inStride = 1, outStride = 1;
        
        // For input: compute how many elements forward is one step of vecVar
        if (!inAcc->indexCoeffs.empty()) {
            auto inDims = arrayDims.find(input);
            std::vector<std::string> dimSizes;
            if (inDims != arrayDims.end()) dimSizes = inDims->second;
            
            // Calculate cumulative stride: sum of (coeff[vecVar] * stride_of_that_dimension) for all dims
            size_t totalStride = 0;
            for (size_t d_idx = 0; d_idx < inAcc->indexCoeffs.size(); ++d_idx) {
                const auto &coeffMap = inAcc->indexCoeffs[d_idx];
                auto it = coeffMap.find(vecVar);
                if (it != coeffMap.end()) {
                    try {
                        int coeff = std::stoi(it->second);
                        // Compute stride for this dimension (product of all subsequent dimensions)
                        size_t dimStride = 1;
                        for (size_t ds = d_idx + 1; ds < dimSizes.size(); ++ds) {
                            try { dimStride *= std::stoi(dimSizes[ds]); } catch(...) {}
                        }
                        totalStride += coeff * dimStride;
                    } catch(...) {}
                }
            }
            if (totalStride > 1) inStride = totalStride;
        }
        
        // For output: compute how many elements forward is one step of vecVar
        if (!outAcc->indexCoeffs.empty()) {
            auto outDims = arrayDims.find(output);
            std::vector<std::string> dimSizes;
            if (outDims != arrayDims.end()) dimSizes = outDims->second;
            
            size_t totalStride = 0;
            for (size_t d_idx = 0; d_idx < outAcc->indexCoeffs.size(); ++d_idx) {
                const auto &coeffMap = outAcc->indexCoeffs[d_idx];
                auto it = coeffMap.find(vecVar);
                if (it != coeffMap.end()) {
                    try {
                        int coeff = std::stoi(it->second);
                        size_t dimStride = 1;
                        for (size_t ds = d_idx + 1; ds < dimSizes.size(); ++ds) {
                            try { dimStride *= std::stoi(dimSizes[ds]); } catch(...) {}
                        }
                        totalStride += coeff * dimStride;
                    } catch(...) {}
                }
            }
            if (totalStride > 1) outStride = totalStride;
        }

        // Build base offsets (excluding the vectorized variable)
        std::stringstream inBase_ss, outBase_ss;
        if (!inAcc->indexCoeffs.empty()) {
            std::vector<std::string> terms;
            for (size_t d_idx = 0; d_idx < inAcc->indexCoeffs.size(); ++d_idx) {
                const auto &coeffMap = inAcc->indexCoeffs[d_idx];
                // Skip terms that only depend on vecVar
                std::map<std::string, std::string> filtered;
                for (const auto &entry : coeffMap) {
                    if (entry.first != vecVar) filtered[entry.first] = entry.second;
                }
                std::string dimExpr = coeffMapToExpr(filtered, nest);
                if (dimExpr == "0") continue;
                auto dims = arrayDims.find(input);
                if (dims != arrayDims.end() && d_idx + 1 < dims->second.size()) {
                    std::string stride = productOfDims(dims->second, d_idx + 1);
                    terms.push_back("(size_t)(" + dimExpr + ") * (size_t)(" + stride + ")");
                } else {
                    terms.push_back("(" + dimExpr + ")");
                }
            }
            if (!terms.empty()) {
                for (size_t i = 0; i < terms.size(); ++i) {
                    if (i) inBase_ss << " + ";
                    inBase_ss << terms[i];
                }
            }
        }
        if (!outAcc->indexCoeffs.empty()) {
            std::vector<std::string> terms;
            for (size_t d_idx = 0; d_idx < outAcc->indexCoeffs.size(); ++d_idx) {
                const auto &coeffMap = outAcc->indexCoeffs[d_idx];
                std::map<std::string, std::string> filtered;
                for (const auto &entry : coeffMap) {
                    if (entry.first != vecVar) filtered[entry.first] = entry.second;
                }
                std::string dimExpr = coeffMapToExpr(filtered, nest);
                if (dimExpr == "0") continue;
                auto dims = arrayDims.find(output);
                if (dims != arrayDims.end() && d_idx + 1 < dims->second.size()) {
                    std::string stride = productOfDims(dims->second, d_idx + 1);
                    terms.push_back("(size_t)(" + dimExpr + ") * (size_t)(" + stride + ")");
                } else {
                    terms.push_back("(" + dimExpr + ")");
                }
            }
            if (!terms.empty()) {
                for (size_t i = 0; i < terms.size(); ++i) {
                    if (i) outBase_ss << " + ";
                    outBase_ss << terms[i];
                }
            }
        }

        std::string inPtrBase = getTypedArrayBasePtr(input, arrayDims, true);
        std::string outPtrBase = getTypedArrayBasePtr(output, arrayDims, false);
        std::string inBaseOffset = inBase_ss.str().empty() ? "0" : inBase_ss.str();
        std::string outBaseOffset = outBase_ss.str().empty() ? "0" : outBase_ss.str();
        std::string vecVarRvv = vecVar + "_rvv";

        // For strided access, compute the contribution of vecVar to each array's offset
        // (this is needed when vectorizing an inner dimension that strides)
        std::string inVecVarStride = "1";
        if (!inAcc->indexCoeffs.empty()) {
            for (size_t d_idx = 0; d_idx < inAcc->indexCoeffs.size(); ++d_idx) {
                if (inAcc->indexCoeffs[d_idx].count(vecVar) > 0) {
                    // vecVar is in dimension d_idx
                    // stride = coefficient of vecVar * product of dims after this dim
                    std::string coeff = inAcc->indexCoeffs[d_idx].at(vecVar);
                    auto dims = arrayDims.find(input);
                    std::string dimProd = "1";
                    if (dims != arrayDims.end() && d_idx + 1 < dims->second.size()) {
                        dimProd = productOfDims(dims->second, d_idx + 1);
                    }
                    // If coeff is not "1", multiply it with dimProd
                    if (coeff == "1") {
                        inVecVarStride = dimProd;
                    } else if (dimProd == "1") {
                        inVecVarStride = coeff;
                    } else {
                        inVecVarStride = "(" + coeff + " * " + dimProd + ")";
                    }
                    break;
                }
            }
        }
        if (inVecVarStride == "1" && !inAcc->indexExpressions.empty()) {
            for (size_t d_idx = 0; d_idx < inAcc->indexExpressions.size(); ++d_idx) {
                const std::string &idx = inAcc->indexExpressions[d_idx];
                std::smatch m;
                std::regex varMul("\\b" + vecVar + "\\b\\s*\\*\\s*([A-Za-z_][A-Za-z0-9_]*|\\d+)");
                std::regex mulVar("([A-Za-z_][A-Za-z0-9_]*|\\d+)\\s*\\*\\s*\\b" + vecVar + "\\b");
                if (std::regex_search(idx, m, varMul) && m.size() > 1) {
                    inVecVarStride = m[1].str();
                    break;
                }
                if (std::regex_search(idx, m, mulVar) && m.size() > 1) {
                    inVecVarStride = m[1].str();
                    break;
                }
            }
        }
        
        std::string outVecVarStride = "1";
        if (!outAcc->indexCoeffs.empty()) {
            for (size_t d_idx = 0; d_idx < outAcc->indexCoeffs.size(); ++d_idx) {
                if (outAcc->indexCoeffs[d_idx].count(vecVar) > 0) {
                    // vecVar is in dimension d_idx
                    // stride = coefficient of vecVar * product of dims after this dim
                    std::string coeff = outAcc->indexCoeffs[d_idx].at(vecVar);
                    auto dims = arrayDims.find(output);
                    std::string dimProd = "1";
                    if (dims != arrayDims.end() && d_idx + 1 < dims->second.size()) {
                        dimProd = productOfDims(dims->second, d_idx + 1);
                    }
                    // If coeff is not "1", multiply it with dimProd
                    if (coeff == "1") {
                        outVecVarStride = dimProd;
                    } else if (dimProd == "1") {
                        outVecVarStride = coeff;
                    } else {
                        outVecVarStride = "(" + coeff + " * " + dimProd + ")";
                    }
                    break;
                }
            }
        }
        if (outVecVarStride == "1" && !outAcc->indexExpressions.empty()) {
            for (size_t d_idx = 0; d_idx < outAcc->indexExpressions.size(); ++d_idx) {
                const std::string &idx = outAcc->indexExpressions[d_idx];
                std::smatch m;
                std::regex varMul("\\b" + vecVar + "\\b\\s*\\*\\s*([A-Za-z_][A-Za-z0-9_]*|\\d+)");
                std::regex mulVar("([A-Za-z_][A-Za-z0-9_]*|\\d+)\\s*\\*\\s*\\b" + vecVar + "\\b");
                if (std::regex_search(idx, m, varMul) && m.size() > 1) {
                    outVecVarStride = m[1].str();
                    break;
                }
                if (std::regex_search(idx, m, mulVar) && m.size() > 1) {
                    outVecVarStride = m[1].str();
                    break;
                }
            }
        }
        
        // Build complete base pointers including vecVar contribution
        // If stride > 1 (in elements), scale the vecVar by that stride
        std::string inComplete, outComplete;
        if (inVecVarStride == "1") {
            if (inBaseOffset == "0") {
                inComplete = vecVarRvv;
            } else {
                inComplete = inBaseOffset + " + " + vecVarRvv;
            }
        } else {
            // inVecVarStride > 1: scale vecVar when it's the strided dimension
            if (inBaseOffset == "0") {
                inComplete = "(ptrdiff_t)" + vecVarRvv + " * (" + inVecVarStride + ")";
            } else {
                inComplete = inBaseOffset + " + ((ptrdiff_t)" + vecVarRvv + " * (" + inVecVarStride + "))";
            }
        }
        
        if (outVecVarStride == "1") {
            if (outBaseOffset == "0") {
                outComplete = vecVarRvv;
            } else {
                outComplete = outBaseOffset + " + " + vecVarRvv;
            }
        } else {
            if (outBaseOffset == "0") {
                outComplete = "(ptrdiff_t)" + vecVarRvv + " * (" + outVecVarStride + ")";
            } else {
                outComplete = outBaseOffset + " + ((ptrdiff_t)" + vecVarRvv + " * (" + outVecVarStride + "))";
            }
        }

        // Emit load/store: if stride>1 (including symbolic), use vlse/vsse; else use vle/vse
        inComplete = sanitizeOffsetExpr(inComplete);
        outComplete = sanitizeOffsetExpr(outComplete);
        std::string inStrideExpr = (inVecVarStride != "1") ? inVecVarStride : std::to_string(inStride);
        std::string outStrideExpr = (outVecVarStride != "1") ? outVecVarStride : std::to_string(outStride);
        bool useStridedAccess = !(inStrideExpr == "1" && outStrideExpr == "1");

        if (!useStridedAccess) {
            // Contiguous vectors at this axis
            std::string inPtrExpr;
            if (inBaseOffset == "0") {
                inPtrExpr = inPtrBase + " + (" + vecVarRvv + ")";
            } else {
                inPtrExpr = inPtrBase + " + (" + inBaseOffset + " + " + vecVarRvv + ")";
            }
            std::string outPtrExpr;
            if (outBaseOffset == "0") {
                outPtrExpr = outPtrBase + " + (" + vecVarRvv + ")";
            } else {
                outPtrExpr = outPtrBase + " + (" + outBaseOffset + " + " + vecVarRvv + ")";
            }
            line(ss, d, vfloat_t() + " v_data = " + generateVle(inPtrExpr, "vl") + ";");
            line(ss, d, generateVse(outPtrExpr, "v_data", "vl") + ";");
          } else {
                // Strided case: compute typed bases then use byte strides in RVV intrinsics
                ss << "    size_t in_elem_off = (size_t)(" << inComplete << ");\n";
                ss << "    size_t out_elem_off = (size_t)(" << outComplete << ");\n";
                ss << "    const " << m_type_info.c_type << "* in_base = (" << inPtrBase << ") + in_elem_off;\n";
                ss << "    " << m_type_info.c_type << "* out_base = (" << outPtrBase << ") + out_elem_off;\n";
                     ss << "    " << vfloat_t() << " v_data = "
                         << generateVlse("in_base", "(ptrdiff_t)(" + inStrideExpr + " * sizeof(" + m_type_info.c_type + "))", "vl")
                         << ";\n";
                     ss << "    "
                         << generateVsse("out_base", "(ptrdiff_t)(" + outStrideExpr + " * sizeof(" + m_type_info.c_type + "))", "v_data", "vl")
                         << ";\n";
        }

        // Close all loops (we opened n loops total)
        for (size_t i = 0; i < n; ++i) end(ss, --d);
        return ss.str();
    }

    std::string generateScalarFallback(const OperationAnalysis &analysis,
                                       const std::map<std::string, std::vector<std::string>> &arrayDims) {
        const auto &nest = analysis.loopAnalysis.nest;
        const std::string input = analysis.inputArrays[0];
        const std::string output = analysis.outputArray;
        std::stringstream ss;
        ss << "// Scalar fallback (correct, not vectorized)\n";
        int d = 1;
        for (const auto &L : nest) loop(ss, d++, L.var, L.bound);
        std::string inAccess = generateScalarElementAccess(input, analysis);
        std::string outAccess = generateScalarElementAccess(output, analysis);
        line(ss, d, outAccess + " = " + inAccess + ";");
        for (size_t i = 0; i < nest.size(); ++i) end(ss, --d);
        return ss.str();
    }

    std::string generateScalarElementAccess(const std::string &arrayName,
                                            const OperationAnalysis &analysis) const {
        for (const auto &memAcc : analysis.loopAnalysis.memoryAccesses) {
            if (memAcc.arrayName == arrayName && !memAcc.indexExpressions.empty()) {
                std::string acc = arrayName;
                for (const auto &idx : memAcc.indexExpressions) acc += "[" + idx + "]";
                return acc;
            }
        }
        if (!analysis.loopAnalysis.nest.empty()) return arrayName + "[" + analysis.loopAnalysis.nest[0].var + "]";
        return arrayName + "[0]";
    }

    std::string generateVsetvl(const std::string &remaining) const {
        return "__riscv_vsetvl_e" + CodegenConfig::sew() + lmulNorm() + "(" + remaining + ")";
    }
};

#endif // SLICE_GENERATOR_H
