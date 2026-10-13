#ifndef DETECTOR_UTILS_H
#define DETECTOR_UTILS_H

#include "core/pattern_detector.h"
#include <string>
#include <vector>
#include <map>

class DetectorUtils {
public:
    // Extract stride and padding from loop analysis
    static void extractStrideAndPad(const LoopPatternAnalysis &la, const std::string& var, std::string &stride, std::string &pad);
    
    // Extract kernel size from weight array accesses
    static void extractKernelSize(const LoopPatternAnalysis &la, const std::string& weightArray, std::string &kernelH, std::string &kernelW);
    
    // Detect data layout (NCHW vs NHWC)
    static std::string detectDataLayout(const LoopPatternAnalysis &la);
    
    // Check if a loop performs accumulation/reduction
    static bool isAccumulation(const LoopPatternAnalysis &la);
    
    // Helper to check if a variable is present in an expression
    static bool isVarPresent(const std::string& expr, const std::string& var);
    
    // Detect per-array, per-dimension element strides from memory access patterns
    // Populates the provided map: array name -> vector of stride strings (one per index)
    static void detectArrayStrides(const LoopPatternAnalysis &la, 
                                   const std::map<std::string, std::vector<std::string>> &arrayDims,
                                   std::map<std::string, std::vector<std::string>> &outStrides);
    
    // Helper to check if a string represents a numeric value
    static bool isNumeric(const std::string& str);

    // Normalize index expression strings for more robust parsing
    static std::string normalizeIndexExpr(const std::string &expr);

    // Detect accumulator variable and its initializer RHS within loop analysis.
    // Returns true if an accumulator variable was found. If found, `accVar`
    // will contain the variable name and `accInitRHS` will contain the RHS
    // of its initialization (may be empty if not found).
    static bool detectAccumulatorInit(const LoopPatternAnalysis &la,
                                      size_t reductionLoopIdx,
                                      size_t colLoopIdx,
                                      std::string &accVar,
                                      std::string &accInitRHS);
};

#endif // DETECTOR_UTILS_H