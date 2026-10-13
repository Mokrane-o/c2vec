#include "matchers/LinearMatchers.h"
#include "matchers/DetectorUtils.h"
#include "core/pattern_detector.h" // For OperationAnalysis and LoopPatternAnalysis definitions
#include <algorithm>
#include <map>
#include <set>

LinearMatchers::LinearMatchers() {}

bool LinearMatchers::match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) {
    // Try GEMM detection first, then matmul
    if (detectGEMM(la, op, scalars)) return true;
    if (detectMatMul(la, op, scalars)) return true;
    return false;
}

std::string LinearMatchers::getName() const {
    return "LinearMatchers";
}

bool LinearMatchers::detectGEMM(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    // GEMM requires at least 3 nested loops (M, N, K dimensions)
    // But can have more outer loops for batching/broadcasting
    if (la.nest.size() < 3) return false;

    // Reject if it looks like a convolution (has kernel/filter patterns)
    // Convolution typically has more complex indexing with kernel weights
    bool hasKernelPattern = false;
    for (const auto& acc : la.memoryAccesses) {
        if (!acc.isWrite && !acc.arrayName.empty()) {
            // Look for kernel-like indexing: array[kernel_h][kernel_w] or similar
            for (const auto& idx : acc.indexExpressions) {
                if (idx.find("kernel") != std::string::npos ||
                    idx.find("filter") != std::string::npos ||
                    idx.find("kh") != std::string::npos ||
                    idx.find("kw") != std::string::npos) {
                    hasKernelPattern = true;
                    break;
                }
            }
            if (hasKernelPattern) break;
        }
    }
    if (hasKernelPattern) return false;

    // Check for reduction pattern (K dimension should be innermost and have accumulation)
    // GEMM: C[M][N] += A[M][K] * B[K][N]
    // The innermost loop should be the reduction dimension (K)
    const auto& innerLoop = la.nest.back();
    
    // Check for accumulation in the body statements (look for += or -=)
    bool hasAccumulation = false;
    for (const auto& stmt : innerLoop.bodyStatements) {
        if (stmt.find("+=") != std::string::npos || stmt.find("-=") != std::string::npos) {
            hasAccumulation = true;
            break;
        }
    }

    if (!hasAccumulation) return false;

    // Find output array (the one being written to)
    std::string outputArray;
    std::vector<std::string> inputArrays;
    std::vector<std::string> outputIndices;

    std::vector<std::string> loopVars;
    for (const auto &loop : la.nest) loopVars.push_back(loop.var);

    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) {
            if (acc.arrayName.empty() || acc.indexExpressions.empty()) continue;
            bool isLoopVar = false;
            for (const auto &v : loopVars) {
                if (acc.arrayName == v) {
                    isLoopVar = true;
                    break;
                }
            }
            if (isLoopVar) continue;
            outputArray = acc.arrayName;
            outputIndices = acc.indexExpressions;
        } else if (!acc.arrayName.empty()) {
            // Filter out loop variables
            bool isLoopVar = false;
            for (const auto& loop : la.nest) {
                if (loop.var == acc.arrayName) { 
                    isLoopVar = true; 
                    break; 
                }
            }
            if (!isLoopVar && std::find(inputArrays.begin(), inputArrays.end(), acc.arrayName) == inputArrays.end()) {
                inputArrays.push_back(acc.arrayName);
            }
        }
    }

    if (outputArray.empty() || inputArrays.size() < 2) return false;

    // For GEMM, we expect exactly 2 input arrays (A and B matrices)
    // and the output should be indexed by the outer dimensions
    // The key is that the reduction dimension (innermost loop) should NOT appear in output indices
    std::string reductionVar = innerLoop.var;

    bool reductionInOutput = false;
    for (const auto& idx : outputIndices) {
        if (idx.find(reductionVar) != std::string::npos) {
            reductionInOutput = true;
            break;
        }
    }

    if (reductionInOutput) return false;  // Output shouldn't depend on reduction dimension

    // Check that inputs have the reduction dimension in their indexing
    bool input1HasReduction = false;
    bool input2HasReduction = false;
    std::string input1, input2;

    if (!inputArrays.empty()) input1 = inputArrays[0];
    if (inputArrays.size() > 1) input2 = inputArrays[1];

    for (const auto& acc : la.memoryAccesses) {
        if (!acc.isWrite && acc.arrayName == input1) {
            for (const auto& idx : acc.indexExpressions) {
                if (idx.find(reductionVar) != std::string::npos) {
                    input1HasReduction = true;
                    break;
                }
            }
        }
        if (!acc.isWrite && acc.arrayName == input2) {
            for (const auto& idx : acc.indexExpressions) {
                if (idx.find(reductionVar) != std::string::npos) {
                    input2HasReduction = true;
                    break;
                }
            }
        }
    }

    // In GEMM: A[M][K] * B[K][N] = C[M][N]
    // One input should have reduction in first index position, other in second index position
    // But with multiple dimensions, we need to be more flexible
    if (!(input1HasReduction && input2HasReduction)) return false;

    std::string aName = inputArrays[0];
    std::string bName = inputArrays[1];
    std::string cName;
    for (const auto &acc : la.memoryAccesses) {
        if (acc.isWrite) continue;
        if (acc.arrayName.empty() || acc.arrayName == outputArray) continue;
        if (acc.arrayName == aName || acc.arrayName == bName) continue;
        if (acc.indexExpressions.empty()) continue;

        bool usesReduction = false;
        for (const auto &idx : acc.indexExpressions) {
            if (DetectorUtils::isVarPresent(idx, reductionVar)) {
                usesReduction = true;
                break;
            }
        }
        if (usesReduction) continue;

        cName = acc.arrayName;
        break;
    }

    // Set operation details
    op.type = OperationType::GEMM;
    op.linearOp = "gemm";
    op.outputArray = outputArray;
    op.inputArrays = inputArrays;
    op.matmulA = aName;
    op.matmulB = bName;
    op.matmulC = cName;
    op.isGEMM = true;

    return true;
}

bool LinearMatchers::detectMatMul(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    (void)scalars;

    // Require at least (row, col, reduction) loops.
    if (la.nest.size() < 3) return false;

    // MatMul/GEMM requires reduction accumulation.
    bool hasAccumulation = false;
    for (const auto &loop : la.nest) {
        for (const auto &stmt : loop.bodyStatements) {
            if (stmt.find("+=") != std::string::npos || stmt.find("-=") != std::string::npos) {
                hasAccumulation = true;
                break;
            }
        }
        if (hasAccumulation) break;
    }
    if (!hasAccumulation) return false;

    std::vector<std::string> loopVars;
    for (const auto &l : la.nest) loopVars.push_back(l.var);

    auto isLoopVarName = [&](const std::string &name) {
        return std::find(loopVars.begin(), loopVars.end(), name) != loopVars.end();
    };

    // Helper to check presence of a var in any index expression of an access.
    auto varInAccess = [&](const LoopPatternAnalysis::MemoryAccess *macc, const std::string &var) {
        for (const auto &idx : macc->indexExpressions) {
            if (DetectorUtils::isVarPresent(idx, var)) return true;
        }
        for (const auto &cm : macc->indexCoeffs) {
            if (cm.find(var) != cm.end()) return true;
        }
        return false;
    };

    auto dependsOnAnyLoopVar = [&](const LoopPatternAnalysis::MemoryAccess *macc) {
        for (const auto &v : loopVars) {
            if (varInAccess(macc, v)) return true;
        }
        return false;
    };

    // Pick the main output tensor write. Require indexed write, not scalar alias writes.
    const LoopPatternAnalysis::MemoryAccess *outAcc = nullptr;
    for (const auto &acc : la.memoryAccesses) {
        if (!acc.isWrite) continue;
        if (acc.arrayName.empty() || acc.indexExpressions.empty()) continue;
        if (isLoopVarName(acc.arrayName)) continue;
        if (acc.indexExpressions.size() < 2) continue;
        if (!dependsOnAnyLoopVar(&acc)) continue;

        if (!outAcc || acc.indexExpressions.size() > outAcc->indexExpressions.size()) {
            outAcc = &acc;
        }
    }
    if (!outAcc) return false;
    const std::string outputArray = outAcc->arrayName;

    // Collect candidate input tensor reads, deduplicated by array name.
    std::map<std::string, const LoopPatternAnalysis::MemoryAccess *> inputByName;
    for (const auto &acc : la.memoryAccesses) {
        if (acc.isWrite) continue;
        if (acc.arrayName.empty() || acc.arrayName == outputArray) continue;
        if (acc.indexExpressions.empty()) continue;
        if (isLoopVarName(acc.arrayName)) continue;
        if (!dependsOnAnyLoopVar(&acc)) continue;

        auto it = inputByName.find(acc.arrayName);
        if (it == inputByName.end() || acc.indexExpressions.size() > it->second->indexExpressions.size()) {
            inputByName[acc.arrayName] = &acc;
        }
    }
    if (inputByName.size() < 2) return false;

    std::vector<const LoopPatternAnalysis::MemoryAccess *> inputs;
    inputs.reserve(inputByName.size());
    for (const auto &kv : inputByName) inputs.push_back(kv.second);

    // Find true reduction var: present in at least two inputs, absent from output.
    std::string reductionVar;
    for (auto it = loopVars.rbegin(); it != loopVars.rend(); ++it) {
        const std::string &v = *it;
        if (varInAccess(outAcc, v)) continue;

        int inputHitCount = 0;
        for (const auto *inAcc : inputs) {
            if (varInAccess(inAcc, v)) ++inputHitCount;
        }
        if (inputHitCount >= 2) {
            reductionVar = v;
            break;
        }
    }
    if (reductionVar.empty()) return false;

    // Determine row/col vars from innermost output indexing dimensions.
    std::vector<std::string> outputVarsInOrder;
    for (const auto &idx : outAcc->indexExpressions) {
        for (const auto &v : loopVars) {
            if (DetectorUtils::isVarPresent(idx, v)) {
                if (std::find(outputVarsInOrder.begin(), outputVarsInOrder.end(), v) == outputVarsInOrder.end()) {
                    outputVarsInOrder.push_back(v);
                }
            }
        }
    }

    std::string rowVar;
    std::string colVar;
    for (auto it = outputVarsInOrder.rbegin(); it != outputVarsInOrder.rend(); ++it) {
        if (*it == reductionVar) continue;
        if (colVar.empty()) {
            colVar = *it;
            continue;
        }
        if (rowVar.empty() && *it != colVar) {
            rowVar = *it;
            break;
        }
    }
    if (rowVar.empty() || colVar.empty()) return false;

    // Choose A(row,reduction) and B(reduction,col) from candidate inputs.
    const LoopPatternAnalysis::MemoryAccess *aAcc = nullptr;
    const LoopPatternAnalysis::MemoryAccess *bAcc = nullptr;
    for (const auto *lhs : inputs) {
        if (!varInAccess(lhs, reductionVar) || !varInAccess(lhs, rowVar)) continue;
        for (const auto *rhs : inputs) {
            if (lhs == rhs) continue;
            if (!varInAccess(rhs, reductionVar) || !varInAccess(rhs, colVar)) continue;
            aAcc = lhs;
            bAcc = rhs;
            break;
        }
        if (aAcc && bAcc) break;
    }
    if (!aAcc || !bAcc) return false;
    if (aAcc->arrayName == bAcc->arrayName) return false;

    op.type = OperationType::MATMUL;
    op.linearOp = "matmul";
    op.outputArray = outputArray;
    op.inputArrays = {aAcc->arrayName, bAcc->arrayName};
    op.matmulA = aAcc->arrayName;
    op.matmulB = bAcc->arrayName;
    op.isMatMul = true;

    return true;
}