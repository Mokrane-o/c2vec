#ifndef OPERATION_MATCHER_H
#define OPERATION_MATCHER_H

#include <string>
#include <vector>

// Forward declarations to avoid circular dependency
struct LoopPatternAnalysis;
struct OperationAnalysis;

class OperationMatcher {
public:
    virtual ~OperationMatcher() = default;
    
    // Returns true if it matches the pattern and fills 'op'
    virtual bool match(const LoopPatternAnalysis &la, 
                       const std::vector<std::string> &scalars,
                       OperationAnalysis &op) = 0;
    
    virtual std::string getName() const = 0;
};

#endif // OPERATION_MATCHER_H