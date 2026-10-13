#ifndef CONV_MATCHERS_H
#define CONV_MATCHERS_H

#include "core/OperationMatcher.h"

class ConvMatchers : public OperationMatcher {
public:
    ConvMatchers();

    bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op);
    std::string getName() const;

private:
    bool detectConvolution(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars);
};

#endif // CONV_MATCHERS_H