#include "matchers/SiLUMatchers.h"
#include "matchers/DetectorUtils.h"
#include "core/pattern_detector.h" // For OperationAnalysis and LoopPatternAnalysis definitions
#include <algorithm>
#include <set>
#include <cctype>

SiLUMatchers::SiLUMatchers() {}

bool SiLUMatchers::match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) {
    return detectSiLU(la, op, scalars);
}

std::string SiLUMatchers::getName() const {
    return "SiLUMatchers";
}

bool SiLUMatchers::detectSiLU(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    // SiLU pattern: X * sigmoid(X) or X / (1+exp(-X)) - both are mathematically equivalent
    // Look for patterns where input variable is multiplied or divided with sigmoid expression
    bool hasExpFunc = (la.assignmentRHS.find("exp") != std::string::npos);
    bool hasDivision = (la.assignmentRHS.find('/') != std::string::npos);
    bool hasPlus = (la.assignmentRHS.find('+') != std::string::npos);
    
    if (!hasExpFunc || !hasDivision || !hasPlus) {
        return false;
    }

    // For SiLU, the RHS should start with a variable (not a constant like 1.0f)
    // SiLU: x / (1+exp(-x)) starts with 'x'
    // Sigmoid: 1.0f / (1+exp(-x)) starts with '1'
    if (la.assignmentRHS.empty() || !isalpha(la.assignmentRHS[0])) {
        return false;  // Doesn't start with a variable
    }

    // Additional check: should contain the input variable outside the sigmoid expression
    // Find input arrays
    std::vector<std::string> inputArrays;
    for (const auto& acc : la.memoryAccesses) {
        if (!acc.isWrite && !acc.arrayName.empty()) {
            if (std::find(inputArrays.begin(), inputArrays.end(), acc.arrayName) == inputArrays.end()) {
                inputArrays.push_back(acc.arrayName);
            }
        }
    }

    if (inputArrays.empty()) {
        return false;
    }

    // For SiLU, we expect the RHS to contain the input variable in a multiplication/division context
    // This is a heuristic - if it passes the above checks, it's likely SiLU
    // The priority system will prefer SiLU over sigmoid if both could match

    // Find output array
    std::string outName;
    bool outputIsIndexed = false;
    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) {
            outName = acc.arrayName;
            for (const auto& idx : acc.indexExpressions) {
                if (idx.find(la.loopVar) != std::string::npos) outputIsIndexed = true;
            }
        }
    }
    if (!outputIsIndexed || outName.empty()) {
        return false;
    }

    // For activation functions, only get ONE input array (the X in SiLU)
    std::vector<std::string> paramOrder;
    for (const auto& acc : la.memoryAccesses) {
        if (!acc.isWrite && !acc.arrayName.empty() && !acc.indexExpressions.empty()) {
            if (std::find(paramOrder.begin(), paramOrder.end(), acc.arrayName) == paramOrder.end()) {
                paramOrder.push_back(acc.arrayName);
                break;  // Only take the first input array!
            }
        }
    }

    if (paramOrder.empty()) {
        return false;
    }

    // Set operation details
    op.type = OperationType::SILU;
    op.outputArray = outName;
    op.inputArrays = paramOrder;
    op.elementWiseOp = "silu";
    op.isSiLU = true;

    return true;
}