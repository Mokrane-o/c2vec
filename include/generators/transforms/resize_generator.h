#ifndef RESIZE_GENERATOR_H
#define RESIZE_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include <map>
#include <string>
#include <vector>
#include <sstream>
#include <cmath>

class ResizeGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        // Generate vectorized nearest neighbor resize
        return generateVectorizedResize(analysis, arrayDims);
    }

private:
    std::string generateVectorizedResize(const OperationAnalysis &analysis,
                                 const std::map<std::string, std::vector<std::string>> &arrayDims) {
        std::stringstream ss;
        
        if (analysis.inputArrays.empty() || analysis.outputArray.empty()) {
            return "// Error: Resize operation missing input/output arrays\n";
        }
        
        std::string input = analysis.inputArrays[0];
        std::string output = analysis.outputArray;

        // Mixed-type resize (e.g. float -> _Float16 cast pathways) is not handled safely
        // by this vectorized emitter; keep original code in that case.
        auto inTypeIt = analysis.arrayDataTypes.find(input);
        auto outTypeIt = analysis.arrayDataTypes.find(output);
        if (inTypeIt != analysis.arrayDataTypes.end() && outTypeIt != analysis.arrayDataTypes.end()) {
            if (inTypeIt->second != outTypeIt->second) {
                return "";
            }
        }

        // Some patterns use local pointer aliases (e.g., src_row/dst_row).
        // If chosen names are not in arrayDims, remap to concrete arrays observed in memory accesses.
        auto remapArrayName = [&](const std::string& current, bool wantWrite) -> std::string {
            if (arrayDims.find(current) != arrayDims.end()) return current;

            // Prefer canonical parameter names when available.
            if (wantWrite) {
                auto itCanonicalOut = arrayDims.find("output");
                if (itCanonicalOut != arrayDims.end()) return itCanonicalOut->first;
            } else {
                auto itCanonicalIn = arrayDims.find("input");
                if (itCanonicalIn != arrayDims.end()) return itCanonicalIn->first;
            }

            for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
                if (acc.isWrite == wantWrite && arrayDims.find(acc.arrayName) != arrayDims.end()) {
                    return acc.arrayName;
                }
            }

            // Last resort: choose a plausible array by role.
            for (const auto& kv : arrayDims) {
                const std::string& name = kv.first;
                if (wantWrite && name.find("out") != std::string::npos) return name;
                if (!wantWrite && name.find("in") != std::string::npos) return name;
            }

            return current;
        };

        input = remapArrayName(input, false);
        output = remapArrayName(output, true);
        
        const auto& nest = analysis.loopAnalysis.nest;
        if (nest.size() < 2) return "// Error: Resize needs at least 2D loops\n";
        // Note: current implementation assumes 2D spatial (H, W); 1D arrays not yet supported
        if (nest.size() == 1) {
            return "// Error: Resize on 1D arrays not yet implemented (requires special indexing)\n";
        }
        
        // Detect scale using helper (falls back to heuristics)
        auto itIn = arrayDims.find(input);
        auto itOut = arrayDims.find(output);
        int scale = detectResizeScale(analysis, arrayDims);
        bool isUpsample = true;
        // If dimensions are numeric, determine up/down sample direction
        if (itIn != arrayDims.end() && itOut != arrayDims.end() && itIn->second.size() >= 2 && itOut->second.size() >= 2) {
            try {
                int inH = std::stoi(itIn->second[itIn->second.size() - 2]);
                int outH = std::stoi(itOut->second[itOut->second.size() - 2]);
                isUpsample = (outH > inH);
            } catch(...) {
                isUpsample = true;
            }
        }
        std::string op = isUpsample ? " / " : " * ";
        
        int d = 1;
        ss << "// Simple RVV Nearest Neighbor Resize (scale " << scale << ")\n";
        
        // Generate outer loops
        for (size_t i = 0; i < nest.size() - 2; ++i) {
            loop(ss, d++, nest[i].var, nest[i].bound);
        }
        
        // Output height loop
        loop(ss, d++, nest[nest.size() - 2].var, nest[nest.size() - 2].bound);
        
        // Compute input height
        line(ss, d, "uint32_t in_h = " + nest[nest.size() - 2].var + op + std::to_string(scale) + ";");
        // Clamp to valid input height (ensure in_h < max_height)
        {
            std::string inHBound = (itIn != arrayDims.end() && itIn->second.size() >= 2) ? itIn->second[itIn->second.size() - 2] : nest[nest.size() - 2].bound;
            line(ss, d, "in_h = (in_h >= " + inHBound + ") ? (" + inHBound + " - 1) : in_h;");
        }
        
        bool usePointers = (nest.size() > 2);
        if (usePointers) {
            // Build src_row access
            std::string srcAccess = "&" + input;
            for (size_t i = 0; i < nest.size() - 2; ++i) {
                srcAccess += "[" + nest[i].var + "]";
            }
            srcAccess += "[in_h][0]";
            line(ss, d, "const " + m_type_info.c_type + "* src_row = " + srcAccess + ";");
            
            // Build dst_row access
            std::string dstAccess = "&" + output;
            for (size_t i = 0; i < nest.size() - 2; ++i) {
                dstAccess += "[" + nest[i].var + "]";
            }
            dstAccess += "[" + nest[nest.size() - 2].var + "][0]";
            line(ss, d, m_type_info.c_type + "* dst_row = " + dstAccess + ";");
        }
        
        // Width loop: attempt RVV vectorization when we have a pointer row and a constant scale
        if (usePointers) {
            const std::string vsetvlSuffix = "__riscv_vsetvl_e" + m_sew + lmulNorm();
            // For upsample (op="/"), we need indices floor(w_out/2) → pattern 0,0,1,1,2,2,... which is NOT constant-stride
            // For downsample (op="*"), we need indices w_out*scale → constant-stride pattern, suitable for vlse
            if (scale > 1 && !isUpsample) {
                // Downsample: constant-stride load is correct
                std::string inWBound = (itIn != arrayDims.end() && itIn->second.size() >= 1) ? itIn->second[itIn->second.size() - 1] : nest.back().bound;
                line(ss, d, "#if defined(__riscv_vector)");
                line(ss, d, "for (uint32_t w_rvv = 0; w_rvv < " + nest.back().bound + "; ) {");
                line(ss, d, "    size_t vl = " + vsetvlSuffix + "(" + nest.back().bound + " - w_rvv);");
                line(ss, d, "    uint32_t __w_src = w_rvv * " + std::to_string(scale) + "; if (__w_src >= (uint32_t)(" + inWBound + ")) __w_src = ((uint32_t)(" + inWBound + ") > 0) ? (uint32_t)(" + inWBound + ") - 1 : 0;");
                line(ss, d, "    " + vfloat_t() + " v_data = " + generateVlse("&src_row[__w_src]", "(ptrdiff_t)(" + std::to_string(scale) + " * sizeof(" + m_type_info.c_type + "))", "vl") + ";");
                line(ss, d, "    " + generateVse("&dst_row[w_rvv]", "v_data", "vl") + ";");
                line(ss, d, "    w_rvv += vl;");
                line(ss, d, "}");
                line(ss, d, "#else");
                line(ss, d, "for (uint32_t " + nest.back().var + " = 0; " + nest.back().var + " < " + nest.back().bound + "; ++" + nest.back().var + ") {");
                line(ss, d + 1, "uint32_t in_w = " + nest.back().var + " * " + std::to_string(scale) + ";");
                {
                    std::string inWBound = (itIn != arrayDims.end() && itIn->second.size() >= 1) ? itIn->second[itIn->second.size() - 1] : nest.back().bound;
                    line(ss, d + 1, "in_w = (in_w >= " + inWBound + ") ? (" + inWBound + " - 1) : in_w;");
                }
                line(ss, d + 1, m_type_info.c_type + " data = src_row[in_w];");
                line(ss, d + 1, "dst_row[" + nest.back().var + "] = data;");
                line(ss, d, "}");
                line(ss, d, "#endif");
            } else {
                // Upsample (op="/"): use pairwise-replicate for scale > 1
                // Load source pixels and replicate each to two output positions (0,0,1,1,2,2,...)
                line(ss, d, "#if defined(__riscv_vector)");
                line(ss, d, "for (uint32_t w_rvv = 0; w_rvv < " + nest.back().bound + "; ) {");
                line(ss, d, "    uint32_t rem = " + nest.back().bound + " - w_rvv;");
                line(ss, d, "    uint32_t pairs = rem / " + std::to_string(scale) + ";");
                line(ss, d, "    if (pairs == 0) {");
                line(ss, d, "        dst_row[w_rvv] = src_row[w_rvv / " + std::to_string(scale) + "];");
                line(ss, d, "        w_rvv++;");
                line(ss, d, "        continue;");
                line(ss, d, "    }");
                line(ss, d, "    size_t vl = " + vsetvlSuffix + "(pairs);");
                {
                    std::string inWBoundUp = (itIn != arrayDims.end() && itIn->second.size() >= 1) ? itIn->second[itIn->second.size() - 1] : nest.back().bound;
                    line(ss, d, "    uint32_t __w_src = w_rvv / " + std::to_string(scale) + "; if (__w_src >= (uint32_t)(" + inWBoundUp + ")) __w_src = ((uint32_t)(" + inWBoundUp + ") > 0) ? (uint32_t)(" + inWBoundUp + ") - 1 : 0;");
                }
                line(ss, d, "    " + vfloat_t() + " vin = " + generateVle("&src_row[__w_src]", "vl") + ";");
                // For generic scale, emit strided stores to replicate each element
                for (int rep = 0; rep < scale; ++rep) {
                    line(ss, d, "    " + generateVsse("&dst_row[w_rvv + " + std::to_string(rep) + "]", "(ptrdiff_t)(" + std::to_string(scale) + " * sizeof(" + m_type_info.c_type + "))", "vin", "vl") + ";");
                }
                line(ss, d, "    w_rvv += vl * " + std::to_string(scale) + ";");
                line(ss, d, "}");
                line(ss, d, "#else");
                line(ss, d, "// Scalar fallback: iterate and compute input index per output");
                line(ss, d, "for (uint32_t " + nest.back().var + " = 0; " + nest.back().var + " < " + nest.back().bound + "; ++" + nest.back().var + ") {");
                line(ss, d + 1, "uint32_t in_w = " + nest.back().var + " / " + std::to_string(scale) + ";");
                {
                    std::string inWBound = (itIn != arrayDims.end() && itIn->second.size() >= 1) ? itIn->second[itIn->second.size() - 1] : nest.back().bound;
                    line(ss, d + 1, "in_w = (in_w >= " + inWBound + ") ? (" + inWBound + " - 1) : in_w;");
                }
                line(ss, d + 1, m_type_info.c_type + " data = src_row[in_w];");
                line(ss, d + 1, "dst_row[" + nest.back().var + "] = data;");
                line(ss, d, "}");
                line(ss, d, "#endif");
            }
        } else {
            // Non-pointer case: keep scalar access for correctness
            loop(ss, d++, nest.back().var, nest.back().bound);

            // Compute input width and clamp to valid range
            line(ss, d, "uint32_t in_w = " + nest.back().var + op + std::to_string(scale) + ";");
            {
                std::string inWBound = (itIn != arrayDims.end() && itIn->second.size() >= 1) ? itIn->second[itIn->second.size() - 1] : nest.back().bound;
                line(ss, d, "in_w = (in_w >= " + inWBound + ") ? (" + inWBound + " - 1) : in_w;");
            }

            // Load from input (scalar)
            std::string inAccess;
            inAccess = input;
            for (size_t i = 0; i < nest.size() - 2; ++i) inAccess += "[" + nest[i].var + "]";
            inAccess += "[in_h][in_w]";
            line(ss, d, m_type_info.c_type + " data = " + inAccess + ";");

            // Store to output (scalar)
            std::string outAccess = output;
            for (size_t i = 0; i < nest.size() - 2; ++i) outAccess += "[" + nest[i].var + "]";
            outAccess += "[" + nest[nest.size() - 2].var + "][" + nest.back().var + "]";
            line(ss, d, outAccess + " = data;");
            for (int i = 0; i < (int)nest.size(); ++i) end(ss, d--);
        }
        
        // Close remaining loops (in usePointers case, w loop already closed, so close nest.size()-1; in non-pointer case, all user-requested loops closed by non-pointer block)
        int loopsToClose = usePointers ? (int)nest.size() - 1 : 0;
        for (int i = 0; i < loopsToClose; ++i) end(ss, d--);
        
        return ss.str();
    }

private:
    /**
     * @brief Intelligently detect resize scale from AST patterns and array dimensions
     * 
     * Analyzes memory access patterns, loop bounds, and array dimensions to determine
     * the resize scale factor. This replaces hardcoded defaults with intelligent detection.
     */
    int detectResizeScale(const OperationAnalysis &analysis, const std::map<std::string, std::vector<std::string>> &arrayDims) {
        // First, try to use explicitly configured scale if available
        try {
            int configuredScale = std::stoi(analysis.resizeScale);
            if (configuredScale > 1) return configuredScale;
        } catch(...) {}
        
        // Method 1: Detect from array dimension ratios
        auto itIn = arrayDims.find(analysis.inputArrays[0]);
        auto itOut = arrayDims.find(analysis.outputArray);
        
        if (itIn != arrayDims.end() && itOut != arrayDims.end() && 
            itIn->second.size() >= 2 && itOut->second.size() >= 2) {
            // Assume last two dimensions are spatial (H, W)
            try {
                int inH = std::stoi(itIn->second[itIn->second.size() - 2]);
                int inW = std::stoi(itIn->second[itIn->second.size() - 1]);
                int outH = std::stoi(itOut->second[itOut->second.size() - 2]);
                int outW = std::stoi(itOut->second[itOut->second.size() - 1]);
                
                int scaleH = outH / inH;
                int scaleW = outW / inW;
                
                // Check if scales are consistent
                if (scaleH == scaleW && scaleH > 1) {
                    return scaleH;
                }
            } catch(...) {}
        }
        
        // Method 2: Detect from index expression patterns
        for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
            if (!acc.isWrite && !acc.indexExpressions.empty()) {
                for (const auto& idxExpr : acc.indexExpressions) {
                    // Look for division: "var / scale"
                    size_t divPos = idxExpr.find(" / ");
                    if (divPos != std::string::npos) {
                        std::string after = idxExpr.substr(divPos + 3);
                        size_t end = after.find_first_not_of("0123456789");
                        if (end == std::string::npos) end = after.size();
                        try {
                            int detectedScale = std::stoi(after.substr(0, end));
                            if (detectedScale > 1) return detectedScale;
                        } catch(...) {}
                    }
                    
                    // Look for right shift: "var >> shift" (equivalent to var / (1<<shift))
                    size_t shiftPos = idxExpr.find(" >> ");
                    if (shiftPos != std::string::npos) {
                        std::string after = idxExpr.substr(shiftPos + 4);
                        size_t end = after.find_first_not_of("0123456789");
                        if (end == std::string::npos) end = after.size();
                        try {
                            int shift = std::stoi(after.substr(0, end));
                            int scale = 1 << shift;
                            if (scale > 1) return scale;
                        } catch(...) {}
                    }
                    
                    // Look for multiplication in output indices: "var * scale"
                    size_t mulPos = idxExpr.find(" * ");
                    if (mulPos != std::string::npos) {
                        std::string after = idxExpr.substr(mulPos + 3);
                        size_t end = after.find_first_not_of("0123456789");
                        if (end == std::string::npos) end = after.size();
                        try {
                            int detectedScale = std::stoi(after.substr(0, end));
                            if (detectedScale > 1) return detectedScale;
                        } catch(...) {}
                    }
                }
            }
        }
        
        // Method 3: Detect from loop bound relationships
        const auto& nest = analysis.loopAnalysis.nest;
        if (nest.size() >= 2) {
            // Compare bounds of spatial loops (typically last two)
            try {
                int bound1 = std::stoi(nest[nest.size() - 2].bound);
                int bound2 = std::stoi(nest[nest.size() - 1].bound);
                
                // Look for input/output array bounds in function parameters
                for (const auto& scalar : analysis.scalars) {
                    // This is a simplified heuristic - in practice, you'd need more sophisticated
                    // analysis of the function's parameter declarations
                }
            } catch(...) {}
        }
        
        // Final fallback: return 2 (most common scale)
        return 2;
    }
};

#endif // RESIZE_GENERATOR_H