#ifndef SIGMOID_MATCHERS_H
#define SIGMOID_MATCHERS_H

#include "core/OperationMatcher.h"

class SigmoidMatchers : public OperationMatcher {
public:
    SigmoidMatchers();

    bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op);
    std::string getName() const;

private:
    bool detectSigmoid(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
};

#endif // SIGMOID_MATCHERS_H