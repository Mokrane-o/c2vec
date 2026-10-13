#include "matchers/SliceMatchers.h"
#include "matchers/DetectorUtils.h"
#include "core/pattern_detector.h" // For OperationAnalysis and LoopPatternAnalysis definitions
#include <algorithm>
#include <set>
#include <iostream>

SliceMatchers::SliceMatchers() {}

bool SliceMatchers::match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) {
    return detectSlice(la, op, scalars);
}

std::string SliceMatchers::getName() const {
    return "SliceMatchers";
}

bool SliceMatchers::detectSlice(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    // Detect slice operations: copying data from one array to another with simple indexing
    
    if (la.nest.empty()) return false;
    
    // Find output array (write access)
    std::string outputArray;
    int numWrites = 0;
    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) {
            if (!outputArray.empty()) {
                // Multiple outputs not supported
                return false;
            }
            outputArray = acc.arrayName;
            numWrites++;
        }
    }
    if (outputArray.empty()) return false;
    
    // Find input arrays (read accesses)
    std::set<std::string> inputArrays;
    int numReads = 0;
    for (const auto& acc : la.memoryAccesses) {
        if (!acc.isWrite && acc.arrayName != outputArray) {
            // Only count actual array accesses (with indices), not scalar variables
            if (!acc.indexExpressions.empty()) {
                inputArrays.insert(acc.arrayName);
                numReads++;
            }
        }
    }
    
    // For slice operations, we expect exactly one input array
    if (inputArrays.size() != 1) return false;
    
    std::string inputArray = *inputArrays.begin();
    
    // Debug: print what we found
    // (Use comments since we're in matcher, output goes to generated code via op comments)
    
    // Check that indexing contains only loop variables and affine expressions
    // (allow arithmetic with loop variables, but not with computed intermediate variables)
    for (const auto& acc : la.memoryAccesses) {
        for (const auto& idx : acc.indexExpressions) {
            // Reject if index contains computed variables (src_, in_, etc.) or bitwise ops
            if (idx.find("src_") != std::string::npos ||  // computed source indices
                idx.find("in_") != std::string::npos ||   // computed input indices
                idx.find(">>") != std::string::npos ||
                idx.find("<<") != std::string::npos) {
                return false;  // This uses computed intermediate variables, likely not a simple slice
            }
        }
    }
    
    // Reject if assignmentRHS contains top-level arithmetic operations (not a simple copy/access)
    // Top-level means not inside array indices, e.g., "input[i][j*2]" is OK (strided access),
    // but "input[i] * 2" or "input[i] + input[j]" would be rejected.
    // For now, trust that if indexCoeffs exist, the indices are properly analyzed
    // and we can vectorize them. Reject only if there's actual computation in RHS.
    std::string rhsBody = la.assignmentRHS;
    
    //Remove array indices from consideration to avoid falsely rejecting strided patterns
    size_t bracketPos = 0;
    while ((bracketPos = rhsBody.find('[')) != std::string::npos) {
        size_t closeBracket = rhsBody.find(']', bracketPos);
        if (closeBracket != std::string::npos) {
            rhsBody.erase(bracketPos, closeBracket - bracketPos + 1);
        } else {
            break;
        }
    }

    // Reject ordinary function calls here so unary math ops can be handled by
    // the elementwise matcher instead of being mistaken for a copy/slice.
    size_t parenPos = rhsBody.find('(');
    if (parenPos != std::string::npos) {
        size_t nameEnd = parenPos;
        while (nameEnd > 0 && std::isspace(static_cast<unsigned char>(rhsBody[nameEnd - 1]))) {
            --nameEnd;
        }
        size_t nameStart = nameEnd;
        while (nameStart > 0 && (std::isalnum(static_cast<unsigned char>(rhsBody[nameStart - 1])) || rhsBody[nameStart - 1] == '_' || rhsBody[nameStart - 1] == '.')) {
            --nameStart;
        }
        std::string fnName = rhsBody.substr(nameStart, nameEnd - nameStart);
        if (!fnName.empty() && fnName != "MAX" && fnName != "MIN") {
            return false;
        }
    }
    
    // Now check if there's arithmetic outside array indices
    if (rhsBody.find('+') != std::string::npos ||
        rhsBody.find('-') != std::string::npos ||
        rhsBody.find('*') != std::string::npos ||
        rhsBody.find('/') != std::string::npos ||
        rhsBody.find('?') != std::string::npos ||  // ternary operator
        rhsBody.find("exp") != std::string::npos || // function calls
        rhsBody.find("MAX") != std::string::npos ||
        rhsBody.find("MIN") != std::string::npos) {
        return false;  // This has actual computation, not a simple slice
    }
    
    op.type = OperationType::SLICE;
    op.outputArray = outputArray;
    op.inputArrays = {inputArray};
    
    return true;
}