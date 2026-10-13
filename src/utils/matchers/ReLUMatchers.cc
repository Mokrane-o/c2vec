#include "matchers/ReLUMatchers.h"
#include "matchers/DetectorUtils.h"
#include "core/pattern_detector.h" // For OperationAnalysis and LoopPatternAnalysis definitions
#include <algorithm>
#include <set>

ReLUMatchers::ReLUMatchers() {}

bool ReLUMatchers::match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) {
    return detectReLU(la, op, scalars);
}

std::string ReLUMatchers::getName() const {
    return "ReLUMatchers";
}

bool ReLUMatchers::detectReLU(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    // ReLU pattern: X > 0 ? X : 0 or similar conditional assignment
    if (la.assignmentRHS.find('?') == std::string::npos) {
        return false;
    }

    // Check for ReLU pattern: X > 0 ? X : 0
    if (la.assignmentRHS.find('>') != std::string::npos &&
        la.assignmentRHS.find('0') != std::string::npos &&
        la.assignmentRHS.find(':') != std::string::npos) {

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

        // Get input arrays
        std::vector<std::string> paramOrder;
        std::set<std::string> rhsArrays;
        std::string rhs = la.assignmentRHS;
        size_t pos = 0;
        while ((pos = rhs.find('[', pos)) != std::string::npos) {
            size_t start = pos;
            while (start > 0 && (isalnum(rhs[start-1]) || rhs[start-1] == '_')) start--;
            std::string arr = rhs.substr(start, pos - start);
            if (!arr.empty() && arr != outName) {
                rhsArrays.insert(arr);
            }
            pos++;
        }
        paramOrder.assign(rhsArrays.begin(), rhsArrays.end());

        if (paramOrder.empty()) {
            return false;
        }

        // Set operation details
        op.type = OperationType::RELU;
        op.outputArray = outName;
        op.inputArrays = paramOrder;
        op.elementWiseOp = "relu";
        op.isReLU = true;

        return true;
    }

    return false;
}