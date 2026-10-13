#include "core/pattern_detector.h"
#include "matchers/ConvMatchers.h"
#include "matchers/PoolMatchers.h"
#include "matchers/LinearMatchers.h"
#include "matchers/SiLUMatchers.h"
#include "matchers/SigmoidMatchers.h"
#include "matchers/ReLUMatchers.h"
#include "matchers/ResizeMatchers.h"
#include "matchers/SliceMatchers.h"
#include "matchers/ElementwiseMatchers.h"
#include "matchers/DetectorUtils.h"
#include "utils/codegen_config.h"

namespace {

bool isMatcherEnabledByConfig(const OperationMatcher* matcher) {
    if (!matcher) return false;

    if (dynamic_cast<const PoolMatchers*>(matcher)) return CodegenConfig::maxpoolEnabled();
    if (dynamic_cast<const ConvMatchers*>(matcher)) {
        return CodegenConfig::convEnabled() || CodegenConfig::elementwiseEnabled();
    }
    if (dynamic_cast<const LinearMatchers*>(matcher)) return CodegenConfig::matmulEnabled();
    if (dynamic_cast<const ResizeMatchers*>(matcher)) return CodegenConfig::resizeEnabled();
    if (dynamic_cast<const SliceMatchers*>(matcher)) return CodegenConfig::sliceEnabled();
    if (dynamic_cast<const SiLUMatchers*>(matcher)) {
        return CodegenConfig::siluEnabled() || CodegenConfig::elementwiseEnabled();
    }
    if (dynamic_cast<const SigmoidMatchers*>(matcher)) {
        return CodegenConfig::sigmoidEnabled() || CodegenConfig::elementwiseEnabled();
    }
    if (dynamic_cast<const ReLUMatchers*>(matcher)) {
        return CodegenConfig::reluEnabled() || CodegenConfig::elementwiseEnabled();
    }
    if (dynamic_cast<const ElementwiseMatchers*>(matcher)) return CodegenConfig::elementwiseEnabled();

    return true;
}

} // namespace

PatternDetector::PatternDetector() {
    // Register matchers in priority order
    matchers.push_back(std::make_unique<PoolMatchers>());  // MaxPool first (higher priority)
    matchers.push_back(std::make_unique<ConvMatchers>());  // Then Convolution
    matchers.push_back(std::make_unique<LinearMatchers>());  // Then Linear operations (GEMM/MatMul)
    matchers.push_back(std::make_unique<ResizeMatchers>()); // Resize operations (before slice, catches division/shift)
    matchers.push_back(std::make_unique<SliceMatchers>());  // Slice operations (after resize)
    matchers.push_back(std::make_unique<SiLUMatchers>());   // SiLU activation (has sigmoid + multiply)
    matchers.push_back(std::make_unique<SigmoidMatchers>()); // Sigmoid activation
    matchers.push_back(std::make_unique<ReLUMatchers>());   // ReLU activation
    matchers.push_back(std::make_unique<ElementwiseMatchers>());  // Finally Elementwise operations (lowest priority)
}

OperationAnalysis PatternDetector::detectOperation(const LoopPatternAnalysis &la,
                                                const std::vector<std::string> &scalarParams,
                                                const std::map<std::string, std::vector<std::string>> &arrayDims) {
    // Try each matcher in registration order (priority order)
    for (const auto& matcher : matchers) {
        if (!isMatcherEnabledByConfig(matcher.get())) {
            continue;
        }

        OperationAnalysis result;
        result.loopAnalysis = la;
        result.type = OperationType::UNKNOWN;

        if (matcher->match(la, scalarParams, result)) {
            // Populate array strides for all detected operations to enable strided loads/stores
            DetectorUtils::detectArrayStrides(la, arrayDims, result.arrayStrides);
            return result;
        }
    }

    OperationAnalysis result;
    result.loopAnalysis = la;
    result.type = OperationType::UNKNOWN;
    return result;
}
