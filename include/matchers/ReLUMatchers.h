#ifndef RELU_MATCHERS_H
#define RELU_MATCHERS_H

#include "core/OperationMatcher.h"

class ReLUMatchers : public OperationMatcher {
public:
    ReLUMatchers();

    bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op);
    std::string getName() const;

private:
    bool detectReLU(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
};

#endif // RELU_MATCHERS_H