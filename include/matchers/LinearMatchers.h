#ifndef LINEAR_MATCHERS_H
#define LINEAR_MATCHERS_H

#include "core/OperationMatcher.h"

class LinearMatchers : public OperationMatcher {
public:
    LinearMatchers();

    bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op);
    std::string getName() const;

private:
    bool detectGEMM(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
    bool detectMatMul(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
};

#endif // LINEAR_MATCHERS_H