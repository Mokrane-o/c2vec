#ifndef SLICE_MATCHERS_H
#define SLICE_MATCHERS_H

#include "core/OperationMatcher.h"

class SliceMatchers : public OperationMatcher {
public:
    SliceMatchers();

    bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op);
    std::string getName() const;

private:
    bool detectSlice(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
};

#endif // SLICE_MATCHERS_H