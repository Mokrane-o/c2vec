#ifndef POOL_MATCHERS_H
#define POOL_MATCHERS_H

#include "core/OperationMatcher.h"

class PoolMatchers : public OperationMatcher {
public:
    PoolMatchers();

    bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op);
    std::string getName() const;

private:
    bool detectMaxPool(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
};

#endif // POOL_MATCHERS_H