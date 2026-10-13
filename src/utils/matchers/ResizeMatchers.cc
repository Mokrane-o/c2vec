#include "matchers/ResizeMatchers.h"
#include "matchers/DetectorUtils.h"
#include "core/pattern_detector.h" // For OperationAnalysis and LoopPatternAnalysis definitions
#include <algorithm>
#include <set>

ResizeMatchers::ResizeMatchers() {}

bool ResizeMatchers::match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) {
    return detectResize(la, op, scalars);
}

std::string ResizeMatchers::getName() const {
    return "ResizeMatchers";
}

bool ResizeMatchers::detectResize(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    // Resize has:
    // - Nested loops (typically 4 for batch/channel/h/w, but variable)
    // - Simple assignment: output[...] = input[...]
    // - Input indices contain division/shift or other computed patterns (upsampling/downsampling)
    
    if (la.nest.size() < 2) return false;
    
    // Check for computed indices with division or shift (resize hallmark)
    bool hasDivisionOrShift = false;
    int detectedScale = 1;
    
    // First check loop body statements for division (/) or bit-shift (>>) assignments
    for (const auto& loop : la.nest) {
        for (const auto& stmt : loop.bodyStatements) {
            // Look for division: "var = something / 2" or "var = x / scale"
            size_t divPos = stmt.find('/');
            if (divPos != std::string::npos) {
                hasDivisionOrShift = true;
                // Extract the divisor (e.g., from "x / 2" extract "2")
                std::string after = stmt.substr(divPos + 1);
                size_t start = after.find_first_not_of(" \t");
                if (start != std::string::npos) {
                    size_t end = after.find_first_not_of("0123456789", start);
                    if (end == std::string::npos) end = after.size();
                    try {
                        detectedScale = std::stoi(after.substr(start, end - start));
                    } catch(...) {}
                }
                break;
            }
            
            // Look for right shift: "var = x >> 1" (equivalent to x / 2)
            size_t shiftPos = stmt.find(">>");
            if (shiftPos != std::string::npos) {
                hasDivisionOrShift = true;
                std::string after = stmt.substr(shiftPos + 2);
                size_t start = after.find_first_not_of(" \t");
                if (start != std::string::npos) {
                    size_t end = after.find_first_not_of("0123456789", start);
                    if (end == std::string::npos) end = after.size();
                    try {
                        int shift = std::stoi(after.substr(start, end - start));
                        detectedScale = 1 << shift;
                    } catch(...) {}
                }
                break;
            }
        }
        if (hasDivisionOrShift) break;
    }
    
    // If no division/shift found in loop body, check index expressions
    if (!hasDivisionOrShift) {
        for (const auto& acc : la.memoryAccesses) {
            for (const auto& idxExpr : acc.indexExpressions) {
                // Look for division: "x / 2", "x / 3", etc.
                size_t divPos = idxExpr.find('/');
                if (divPos != std::string::npos) {
                    hasDivisionOrShift = true;
                    // Extract the divisor (e.g., from "x / 2" extract "2")
                    std::string after = idxExpr.substr(divPos + 1);
                    size_t start = after.find_first_not_of(" \t");
                    if (start != std::string::npos) {
                        size_t end = after.find_first_not_of("0123456789", start);
                        if (end == std::string::npos) end = after.size();
                        try {
                            detectedScale = std::stoi(after.substr(start, end - start));
                        } catch(...) {}
                    }
                    break;
                }
                
                // Look for right shift: "x >> 1" (equivalent to x / 2)
                size_t shiftPos = idxExpr.find(">>");
                if (shiftPos != std::string::npos) {
                    hasDivisionOrShift = true;
                    std::string after = idxExpr.substr(shiftPos + 2);
                    size_t start = after.find_first_not_of(" \t");
                    if (start != std::string::npos) {
                        size_t end = after.find_first_not_of("0123456789", start);
                        if (end == std::string::npos) end = after.size();
                        try {
                            int shift = std::stoi(after.substr(start, end - start));
                            detectedScale = 1 << shift;
                        } catch(...) {}
                    }
                    break;
                }
            }
            if (hasDivisionOrShift) break;
        }
    }
    
    // If no division/shift found in indices, fall through
    if (!hasDivisionOrShift) return false;
    
    // Must be a simple assignment (no complex operations in the RHS expression itself)
    std::string rhs = la.assignmentRHS;
    // Remove array access parts to check the core expression
    size_t bracketPos;
    while ((bracketPos = rhs.find('[')) != std::string::npos) {
        size_t endBracket = rhs.find(']', bracketPos);
        if (endBracket != std::string::npos) {
            rhs.erase(bracketPos, endBracket - bracketPos + 1);
        } else {
            break;
        }
    }
    
    // RHS should be just array name after bracket removal
    if (rhs.find('+') != std::string::npos ||
        rhs.find('*') != std::string::npos ||
        rhs.find('-') != std::string::npos ||
        rhs.find('/') != std::string::npos ||
        rhs.find('?') != std::string::npos) {
        return false;
    }
    
    // Populate operation details
    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) {
            op.outputArray = acc.arrayName;
        } else if (!acc.indexExpressions.empty()) {
            if (std::find(op.inputArrays.begin(), op.inputArrays.end(), acc.arrayName) == op.inputArrays.end()) {
                op.inputArrays.push_back(acc.arrayName);
            }
        }
    }
    
    op.resizeScale = std::to_string(detectedScale);
    op.type = OperationType::RESIZE;
    
    return true;
}