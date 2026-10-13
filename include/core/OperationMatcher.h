#ifndef OPERATION_MATCHER_H
#define OPERATION_MATCHER_H

#include "utils/ast_analyzer.h"

struct OperationAnalysis;

class OperationMatcher {
public:
    virtual ~OperationMatcher() = default;
    virtual bool match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) = 0;
    virtual std::string getName() const = 0;
};

#endif // OPERATION_MATCHER_H