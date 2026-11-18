#ifndef ELEMENTWISE_GENERATOR_H
#define ELEMENTWISE_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include <map>
#include <set>
#include <string>
#include <vector>
#include <sstream>
#include <cmath>
#include <iostream>
#include <regex>
#include <cctype>

#include "../../utils/codegen_config.h"

class ElementWiseGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        std::stringstream ss;
        
        // Safety Check: Ensure we have input arrays
        if (analysis.inputArrays.empty()) {
            return "// Error: ElementWise operation detected but no input arrays found.\n";
        }

        std::string out = analysis.outputArray;
        // Use detected inputs, defaulting to safety placeholders if something went wrong
        std::string A = analysis.inputArrays.size() > 0 ? analysis.inputArrays[0] : "A";
        std::string B = analysis.inputArrays.size() > 1 ? analysis.inputArrays[1] : "B";
        
        const auto& nest = analysis.loopAnalysis.nest;
        int d = 1;

        // Generic Fallback: Nested Loops Generation
        auto itOut = arrayDims.find(out);
        std::vector<std::string> dims = (itOut != arrayDims.end()) ? itOut->second : std::vector<std::string>();
        // Fallback to loop bounds if array dims are missing (e.g. pointers)
        if (dims.empty()) {
             for (const auto& l : nest) dims.push_back(l.bound);
        }
        // For flattened access (e.g., ((float*)a)[i] on multi-D array), use loop dims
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

        auto unaryCallName = [&](const std::string& fn) -> std::string {
            if (fn.empty()) return fn;
            std::string typeTag = "f32";
            if (m_type_info.c_type == "double") {
                typeTag = "f64";
            } else if (m_type_info.c_type == "_Float16" || m_type_info.c_type == "__fp16") {
                typeTag = "f16";
            }
            return "rvv_" + fn + "_" + typeTag + m_lmul;
        };

        if (!analysis.unaryMathFunc.empty()) {
            std::string unaryFn = unaryCallName(analysis.unaryMathFunc);
            smLoop(ss, d++, lastVar, dims.back());

            std::string aIdx = getAccessIdx(A, analysis);
            bool aUsesLast = hasIndexVar(aIdx, lastVar);
            if (!aUsesLast) {
                line(ss, d, vfloat_t() + " v_a = " + generateVfmv_v_f(A + aIdx, "vl") + ";");
            } else {
                line(ss, d, vfloat_t() + " v_a = " + generateVle("&" + A + aIdx, "vl") + ";");
            }

            line(ss, d, vfloat_t() + " v_res = " + unaryFn + "(v_a, vl);");

            std::string yIdx = getAccessIdx(out, analysis);
            line(ss, d, generateVse("&" + out + yIdx, "v_res", "vl") + ";");

            line(ss, d, lastVar + "_rvv += vl;");

            while (d > 1) end(ss, --d);
            return ss.str();
        }

        smLoop(ss, d++, lastVar, dims.back());

        bool inferredScalarAdd = false;
        std::string inferredScalarExpr;
        bool needsScalarRecovery = analysis.elementWiseOp.empty() || (analysis.elementWiseOp == "+" && !analysis.isScalarOp);
        if (analysis.inputArrays.size() == 1 && needsScalarRecovery && !analysis.loopAnalysis.assignmentRHS.empty()) {
            std::smatch m;
            std::regex addScalarPat(R"(.+\+\s*([*]?[A-Za-z_][A-Za-z0-9_]*(?:\s*\[\s*0\s*\])?))");
            if (std::regex_match(analysis.loopAnalysis.assignmentRHS, m, addScalarPat) && m.size() > 1) {
                inferredScalarExpr = m[1].str();
                inferredScalarAdd = true;
            }
        }

        auto isLiteralScalar = [](const std::string& s) -> bool {
            if (s.empty()) return false;
            if (s.find_first_not_of("0123456789.+-fF") == std::string::npos) return true;
            return false;
        };

        auto compactExpr = [](const std::string& expr) -> std::string {
            std::string compact;
            compact.reserve(expr.size());
            for (char ch : expr) {
                if (!std::isspace(static_cast<unsigned char>(ch))) {
                    compact.push_back(ch);
                }
            }
            return compact;
        };

        auto hasPointerDerefToken = [&](const std::string& expr, const std::string& var) -> bool {
            if (var.empty()) return false;
            const std::string token = "*" + var;
            size_t pos = expr.find(token);
            while (pos != std::string::npos) {
                const size_t after = pos + token.size();
                // Treat '*var[' as multiplication by indexed tensor, not pointer dereference.
                if (after >= expr.size() || expr[after] != '[') {
                    return true;
                }
                pos = expr.find(token, pos + 1);
            }
            return false;
        };

        auto vfScalarArgExpr = [&](const std::string& expr) -> std::string {
            if (CodegenConfig::sew() == "16") {
                return "(_Float16)(" + expr + ")";
            }
            return expr;
        };

        auto buildZeroIndexedExpr = [&](const std::string& name, bool includeFirstIndex) -> std::string {
            auto it = arrayDims.find(name);
            if (it == arrayDims.end() || it->second.empty()) return includeFirstIndex ? (name + "[0]") : name;

            std::string expr = name;
            size_t startIdx = includeFirstIndex ? 0 : 1;
            for (size_t i = startIdx; i < it->second.size(); ++i) {
                expr += "[0]";
            }
            return expr;
        };

        auto normalizeScalarExpr = [&](const std::string& rawExpr, const std::string& scalarVar, const std::string& accessType) -> std::string {
            std::string expr = rawExpr;
            if (expr.empty()) expr = scalarVar;

            if (isLiteralScalar(expr)) return expr;

            if (!scalarVar.empty() && expr == scalarVar && arrayDims.find(scalarVar) != arrayDims.end()) {
                return buildZeroIndexedExpr(scalarVar, true);
            }

            if (!scalarVar.empty() && accessType == "*") {
                if (expr == "*" + scalarVar && arrayDims.find(scalarVar) != arrayDims.end()) {
                    return buildZeroIndexedExpr(scalarVar, true);
                }
            }

            if (!scalarVar.empty() && accessType == "[0]") {
                if (expr == scalarVar + "[0]" && arrayDims.find(scalarVar) != arrayDims.end()) {
                    return buildZeroIndexedExpr(scalarVar, true);
                }
            }

            return expr;
        };

        // Helper to compute array indices safely
        auto getEnhancedIdx = [&](const std::string& name) -> std::string {
            std::vector<std::string> components = getAccessIdxComponents(name, analysis);
            auto it = arrayDims.find(name);
            
            // If it's not in arrayDims, assume [lastVar] for pointers
            if (it == arrayDims.end()) return "[" + lastVar + "]";

            if (components.empty()) {
                return fullIdx + "[" + lastVar + "]";
            }
            
            const auto& arrayShape = it->second;
            
            // For lower-rank arrays (e.g., [1, 8400] in [1, 4, 8400]), handle broadcasting
            // with standard trailing-dimension alignment.
            if (components.size() < dims.size()) {
                std::vector<std::string> broadcastComponents;
                size_t outRank = dims.size();
                size_t arrayRank = arrayShape.size();
                size_t offset = (outRank > arrayRank) ? (outRank - arrayRank) : 0;

                for (size_t j = 0; j < arrayRank; ++j) {
                    size_t outDim = offset + j;

                    std::string varName;
                    if (outDim < dims.size() - 1) {
                        varName = (outDim < nest.size()) ? nest[outDim].var : "i" + std::to_string(outDim);
                    } else {
                        varName = lastVar;
                    }

                    // Broadcast dimensions (size == 1) must always use constant index 0.
                    if (arrayShape[j] == "1") {
                        broadcastComponents.push_back("0");
                    } else {
                        broadcastComponents.push_back(varName);
                    }
                }

                std::string res;
                for (const auto& p : broadcastComponents) res += "[" + p + "]";
                return res;
            }
            
            // Heuristic to realign vector index if dimensions match but indexing looks constant
            if (components.size() == dims.size()) {
                size_t vectorPos = dims.size() - 1;
                
                // CRITICAL FIX: Verify arrayShape has enough dimensions to prevent SEGFAULT.
                // Pointers (float *x) map to empty arrayShape vectors, but we may be in a loop.
                if (vectorPos < arrayShape.size()) {
                    try {
                        // Check if this dimension is NOT broadcast (size != 1)
                        bool isBroadcast = (arrayShape[vectorPos] == "1");
                        // If it's not broadcast, but the code doesn't use the loop var, force it.
                        // (This handles cases where AST analysis missed the induction var usage)
                        if (!isBroadcast && components[vectorPos].find(lastVar) == std::string::npos) {
                            components[vectorPos] = lastVar;
                        }
                    } catch (...) {
                        // Fallback for symbolic comparisons (e.g. if dim is "N")
                        if (arrayShape[vectorPos] != "1" && components[vectorPos].find(lastVar) == std::string::npos) {
                            components[vectorPos] = lastVar;
                        }
                    }
                } else {
                     // If arrayShape is missing dims (e.g. pointer), assume standard vector access
                     if (components[vectorPos].find(lastVar) == std::string::npos) {
                        components[vectorPos] = lastVar;
                     }
                }
            }

            std::string res;
            for (const auto& p : components) res += "[" + p + "]";
            return res;
        };

        // Generate Instructions
        if (analysis.inputArrays.size() == 1 && !inferredScalarAdd && (analysis.elementWiseOp.empty() || (analysis.elementWiseOp == "+" && !analysis.isScalarOp))) {
            // Pure assignment: Y = X (possibly with complex indexing)
            std::string aIdx = getEnhancedIdx(A);
            bool aUsesLast = hasIndexVar(aIdx, lastVar);
            
            // Dynamically collect variable declarations from the original loop body statements
            std::set<std::string> declarations;
            for (const auto& loop : analysis.loopAnalysis.nest) {
                for (const auto& stmt : loop.bodyStatements) {
                    // Check if it's a variable declaration (has = but not output array, not control flow)
                    if (stmt.find(" = ") != std::string::npos && 
                        stmt.find(out) == std::string::npos && 
                        stmt.find("for") == std::string::npos && 
                        stmt.find("if") == std::string::npos && 
                        stmt.find("while") == std::string::npos) {
                        // Extract the declaration
                        size_t start = stmt.find_first_not_of(" \t");
                        size_t end = stmt.find(';');
                        if (end != std::string::npos) {
                            std::string decl = stmt.substr(start, end - start + 1);
                            declarations.insert(decl);
                        }
                    }
                }
            }
            
            // Add the collected declarations in sorted order
            for (const auto& decl : declarations) {
                line(ss, d, decl);
            }
            
            // Generate vector load based on usage pattern
            if (!aUsesLast) {
                line(ss, d, vfloat_t() + " v_data = " + generateVfmv_v_f(A + aIdx, "vl") + ";");
            } else {
                line(ss, d, vfloat_t() + " v_data = " + generateVle("&" + A + aIdx, "vl") + ";");
            }
            
            std::string yIdx = getEnhancedIdx(out);
            line(ss, d, generateVse("&" + out + yIdx, "v_data", "vl") + ";");
        } else {
            // Binary Operations (+, -, *, /)
            std::string op = inferredScalarAdd ? "add" : (analysis.elementWiseOp == "*" ? "mul" : (analysis.elementWiseOp == "/" ? "div" : (analysis.elementWiseOp == "-" ? "sub" : "add")));
            
            std::string aIdx = getEnhancedIdx(A);
            bool aUsesLast = hasIndexVar(aIdx, lastVar);

            if (!aUsesLast) {
                line(ss, d, vfloat_t() + " v_a = " + generateVfmv_v_f(A + aIdx, "vl") + ";");
            } else {
                line(ss, d, vfloat_t() + " v_a = " + generateVle("&" + A + aIdx, "vl") + ";");
            }

            if (analysis.isScalarOp || inferredScalarAdd) {
                std::string sVar = analysis.scalarVar;
                
                // Check if the scalar is a loop bound (e.g., total size for reshape)
                bool isLoopBound = false;
                for (const auto& loop : analysis.loopAnalysis.nest) {
                    if (sVar == loop.bound) {
                        isLoopBound = true;
                        break;
                    }
                }
                
                if (isLoopBound && !inferredScalarAdd) {
                    // Skip the operation - just copy the data
                    line(ss, d, vfloat_t() + " v_res = v_a;");
                } else {
                    std::string scalarExpr;
                    if (inferredScalarAdd) {
                        scalarExpr = inferredScalarExpr;
                    } else if (analysis.scalarAccessType == "*") {
                        scalarExpr = "*" + sVar;
                    } else if (analysis.scalarAccessType == "[0]") {
                        scalarExpr = sVar + "[0]";
                    } else if (sVar.find('.') != std::string::npos || 
                              (sVar.find_first_of("0123456789") == 0)) {
                        // Literal scalar value (e.g., "1.0f", "2.5", "3")
                        scalarExpr = sVar;
                    } else {
                        // Scalar variable (function parameter)
                        scalarExpr = sVar;
                    }
                    scalarExpr = normalizeScalarExpr(scalarExpr, sVar, analysis.scalarAccessType);
                    line(ss, d, vfloat_t() + " v_res = __riscv_vf" + op + "_vf_" + getTypeSuffix() + "(v_a, " + vfScalarArgExpr(scalarExpr) + ", vl);");
                }
            } else {
                const std::string rhsCompact = compactExpr(analysis.loopAnalysis.assignmentRHS);
                std::string forcedScalarExpr;
                if (!B.empty() && hasPointerDerefToken(rhsCompact, B)) {
                    forcedScalarExpr = "*" + B;
                } else if (!B.empty() &&
                           rhsCompact.find(B + "[0]") != std::string::npos &&
                           rhsCompact.find(B + "[0][") == std::string::npos) {
                    forcedScalarExpr = B + "[0]";
                }

                if (!forcedScalarExpr.empty()) {
                    line(ss, d, vfloat_t() + " v_res = __riscv_vf" + op + "_vf_" + getTypeSuffix() + "(v_a, " + vfScalarArgExpr(forcedScalarExpr) + ", vl);");
                } else if (arrayDims.find(B) == arrayDims.end()) {
                    // B is not in arrayDims — could be a global constant like `scalar_tensor[1]`.
                    // Check if it appears in the RHS with a constant [0] or * dereference access
                    // and emit a scalar broadcast instead of silently dropping the operation.
                    std::string bScalarExpr;
                    if (rhsCompact.find(B + "[0]") != std::string::npos &&
                        rhsCompact.find(B + "[0][") == std::string::npos) {
                        bScalarExpr = B + "[0]";
                    } else if (hasPointerDerefToken(rhsCompact, B)) {
                        bScalarExpr = "*" + B;
                    }
                    if (!bScalarExpr.empty() && !op.empty()) {
                        // Emit scalar-broadcast op: vfadd_vf / vfmul_vf / etc.
                        line(ss, d, vfloat_t() + " v_res = __riscv_vf" + op + "_vf_" + getTypeSuffix() + "(v_a, " + vfScalarArgExpr(bScalarExpr) + ", vl);");
                    } else {
                        // Genuinely no-op (e.g., default placeholder "B" for resize)
                        line(ss, d, vfloat_t() + " v_res = v_a;");
                    }
                } else {
                    std::string bIdx = getEnhancedIdx(B);
                    
                    auto bIt = arrayDims.find(B);
                    bool bUsesLast = hasIndexVar(bIdx, lastVar);
                    
                    if (!bUsesLast) {
                        line(ss, d, vfloat_t() + " v_res = __riscv_vf" + op + "_vf_" + getTypeSuffix() + "(v_a, " + vfScalarArgExpr(B + bIdx) + ", vl);");
                    } else {
                        line(ss, d, vfloat_t() + " v_b = " + generateVle("&" + B + bIdx, "vl") + ";");
                        line(ss, d, vfloat_t() + " v_res = __riscv_vf" + op + "_vv_" + getTypeSuffix() + "(v_a, v_b, vl);");
                    }
                }
            }
            std::string yIdx = getEnhancedIdx(out);
            line(ss, d, generateVse("&" + out + yIdx, "v_res", "vl") + ";");
        }
        line(ss, d, lastVar + "_rvv += vl;");
        
        while (d > 1) end(ss, --d);
        return ss.str();
    }
};

#endif // ELEMENTWISE_GENERATOR_H