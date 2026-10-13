#ifndef ELEMENTWISE_MATCHERS_H
#define ELEMENTWISE_MATCHERS_H

#include "core/OperationMatcher.h"

class ElementwiseMatchers : public OperationMatcher {
public:
    ElementwiseMatchers();

    bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op);
    std::string getName() const;

private:
    bool detectElementWise(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
};

#endif // ELEMENTWISE_MATCHERS_H