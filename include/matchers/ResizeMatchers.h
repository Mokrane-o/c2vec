#ifndef RESIZE_MATCHERS_H
#define RESIZE_MATCHERS_H

#include "core/OperationMatcher.h"

class ResizeMatchers : public OperationMatcher {
public:
    ResizeMatchers();

    bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op);
    std::string getName() const;

private:
    bool detectResize(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
};

#endif // RESIZE_MATCHERS_H