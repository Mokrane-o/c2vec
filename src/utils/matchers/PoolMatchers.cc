#include "matchers/PoolMatchers.h"
#include "matchers/DetectorUtils.h"
#include "core/pattern_detector.h" // For OperationAnalysis and LoopPatternAnalysis definitions
#include <algorithm>
#include <cctype>
#include <set>

namespace {

static std::string trimCopy(const std::string& s) {
    size_t b = 0;
    size_t e = s.size();
    while (b < e && isspace(static_cast<unsigned char>(s[b]))) ++b;
    while (e > b && isspace(static_cast<unsigned char>(s[e - 1]))) --e;
    return s.substr(b, e - b);
}

}

PoolMatchers::PoolMatchers() {}

bool PoolMatchers::match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) {
    return detectMaxPool(la, op, scalars);
}

std::string PoolMatchers::getName() const {
    return "PoolMatchers";
}

bool PoolMatchers::detectMaxPool(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    // MaxPool has:
    // - 4-6 nested loops (batch, channel, out_h, out_w, kernel_h, kernel_w)
    // - MAX() function or comparison with curmax variable
    // - Boundary checks
    if (la.nest.size() < 4) return false;

    // Look for max pattern in assignment RHS or body statements
    bool hasMaxPattern = false;
    bool hasMaxVar = false;

    // Check assignment RHS for MAX function
    if (la.assignmentRHS.find("MAX") != std::string::npos ||
        la.assignmentRHS.find("max") != std::string::npos) {
        hasMaxPattern = true;
    }

    // Check for max variable pattern (curmax = max(curmax, value))
    if (la.assignmentRHS.find("max") != std::string::npos) {
        hasMaxVar = true;
    }

    // Check body statements for max operations
    for (const auto& loop : la.nest) {
        for (const auto& stmt : loop.bodyStatements) {
            if (stmt.find("MAX") != std::string::npos || stmt.find("max") != std::string::npos ||
                stmt.find("fmax") != std::string::npos) {
                hasMaxPattern = true;
            }
        }
    }

    if (!hasMaxPattern && !hasMaxVar) return false;

    // Check for boundary checks (typical in pooling)
    bool hasBoundaryChecks = false;
    for (const auto& guard : la.guards) {
        if (guard.find('<') != std::string::npos || guard.find("&&") != std::string::npos) {
            hasBoundaryChecks = true;
            break;
        }
    }

    if (!hasBoundaryChecks && la.guards.empty()) return false;

    // Identify arrays
    op.type = OperationType::MAXPOOL;
    op.outputArray = "output"; // Default
    op.inputArrays.clear();

    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) op.outputArray = acc.arrayName;
        else if (!acc.indexExpressions.empty()) {
            if (std::find(op.inputArrays.begin(), op.inputArrays.end(), acc.arrayName) == op.inputArrays.end()) {
                op.inputArrays.push_back(acc.arrayName);
            }
        }
    }

    // Extract pooling parameters (similar to convolution)
    if (la.nest.size() >= 3) {
        DetectorUtils::extractStrideAndPad(la, la.nest[2].var, op.strideH, op.padH);
    }
    if (la.nest.size() >= 4) {
        DetectorUtils::extractStrideAndPad(la, la.nest[3].var, op.strideW, op.padW);
    }

    // Infer kernel loops from detected loop variables (k0/k1 or kh/kw).
    // This is required for models like YOLO SPPF that use 5x5 MaxPool.
    std::string kernelH;
    std::string kernelW;

    for (const auto& loop : la.nest) {
        const std::string var = trimCopy(loop.var);
        const std::string bound = trimCopy(loop.bound);
        if (bound.empty()) continue;

        if (var == "k0" || var == "kh") {
            kernelH = bound;
        } else if (var == "k1" || var == "kw") {
            kernelW = bound;
        }
    }

    // Fallback: use first two k* loop bounds if canonical names were not present.
    if (kernelH.empty() || kernelW.empty()) {
        std::vector<std::string> kBounds;
        for (const auto& loop : la.nest) {
            const std::string var = trimCopy(loop.var);
            const std::string bound = trimCopy(loop.bound);
            if (var.empty() || bound.empty()) continue;
            if (var[0] == 'k') {
                kBounds.push_back(bound);
            }
        }
        if (kernelH.empty() && !kBounds.empty()) kernelH = kBounds[0];
        if (kernelW.empty() && kBounds.size() > 1) kernelW = kBounds[1];
    }

    if (kernelH.empty()) kernelH = "2";
    if (kernelW.empty()) kernelW = "2";

    op.kernelH = kernelH;
    op.kernelW = kernelW;

    return true;
}
