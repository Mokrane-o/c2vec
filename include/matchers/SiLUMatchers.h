#ifndef SILU_MATCHERS_H
#define SILU_MATCHERS_H

#include "core/OperationMatcher.h"

class SiLUMatchers : public OperationMatcher {
public:
    SiLUMatchers();

    bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op);
    std::string getName() const;

private:
    bool detectSiLU(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
};

#endif // SILU_MATCHERS_H