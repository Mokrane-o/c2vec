#include "matchers/ElementwiseMatchers.h"
#include "matchers/DetectorUtils.h"
#include "core/pattern_detector.h" // For OperationAnalysis and LoopPatternAnalysis definitions
#include <algorithm>
#include <set>
#include <cctype>

ElementwiseMatchers::ElementwiseMatchers() {}

bool ElementwiseMatchers::match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) {
    return detectElementWise(la, op, scalars);
}

std::string ElementwiseMatchers::getName() const {
    return "ElementwiseMatchers";
}

bool ElementwiseMatchers::detectElementWise(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    std::string outName;
    bool outputIsIndexed = false;
    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) {
            outName = acc.arrayName;
            for (const auto& idx : acc.indexExpressions) {
                if (idx.find(la.loopVar) != std::string::npos) outputIsIndexed = true;
            }
        }
    }
    if (!outputIsIndexed || outName.empty()) {
        return false;
    }

    auto isIdentChar = [](unsigned char ch) -> bool {
        return std::isalnum(ch) || ch == '_';
    };

    auto compactExpr = [](const std::string& expr) -> std::string {
        std::string compact;
        compact.reserve(expr.size());
        for (char ch : expr) {
            if (!std::isspace(static_cast<unsigned char>(ch))) {
                compact.push_back(ch);
            }
        }
        return compact;
    };

    auto detectUnaryMathFunc = [&](const std::string& expr) -> std::string {
        static const std::vector<std::string> funcs = {"sinh", "cosh", "tanh", "sin", "cos", "tan"};
        for (const auto& fn : funcs) {
            for (const auto& prefix : {std::string(""), std::string("std::")}) {
                for (const auto& suffix : {std::string(""), std::string("f")}) {
                    const std::string token = prefix + fn + suffix + "(";
                    size_t pos = expr.find(token);
                    while (pos != std::string::npos) {
                        if (pos == 0 || !isIdentChar(static_cast<unsigned char>(expr[pos - 1]))) {
                            return fn;
                        }
                        pos = expr.find(token, pos + 1);
                    }
                }
            }
        }
        return std::string();
    };

    // Collect input arrays for elementwise operations
    std::vector<std::string> paramOrder;
    std::set<std::string> rhsArrays;
    std::string rhs = la.assignmentRHS;
    size_t pos = 0;
    while ((pos = rhs.find('[', pos)) != std::string::npos) {
        size_t start = pos;
        while (start > 0 && (isalnum(rhs[start-1]) || rhs[start-1] == '_')) start--;
        std::string arr = rhs.substr(start, pos - start);
        if (!arr.empty() && arr != outName) {
            rhsArrays.insert(arr);
        }
        pos++;
    }
    paramOrder.assign(rhsArrays.begin(), rhsArrays.end());

    // Safety check: ensure we have at least one input
    if (paramOrder.empty()) {
        return false;
    }

    const std::string rhsCompact = compactExpr(la.assignmentRHS);
    const std::string unaryMathFunc = detectUnaryMathFunc(rhsCompact);

    if (!unaryMathFunc.empty()) {
        op.type = OperationType::ELEMENTWISE_OP;
        op.outputArray = outName;
        op.inputArrays = paramOrder;
        op.unaryMathFunc = unaryMathFunc;
        return true;
    }

    // Strict check: Reject loops with complex control flow (switch, break, continue)
    for (const auto& loop : la.nest) {
        for (const auto& stmt : loop.bodyStatements) {
            if (stmt.find("switch") != std::string::npos ||
                stmt.find("break") != std::string::npos ||
                stmt.find("continue") != std::string::npos) {
                return false;
            }
        }
    }

    // Strict check: Only simple binary ops without complex functions
    if (la.assignmentRHS.find("(") != std::string::npos) {
        size_t parenPos = la.assignmentRHS.find("(");
        // Check if it's a function call (has alphanumeric chars before '(')
        if (parenPos > 0 && isalnum(la.assignmentRHS[parenPos-1])) {
            // Potential function call - reject unless it's a known one
            if (la.assignmentRHS.find("MAX") == std::string::npos &&
                la.assignmentRHS.find("MIN") == std::string::npos) {
                return false;
            }
        }
    }

    // The elementwise generator emits one RVV instruction for the detected
    // operation.  Do not classify a compound expression such as
    // `(x - mean) * inv_std * scale + bias` as a single binary operation:
    // doing so would silently drop all but the operands selected by the
    // matcher.  Such expressions must remain on the original scalar path
    // until a fused expression generator exists.
    auto binaryOperatorCount = [](const std::string &expr) {
        size_t count = 0;
        for (size_t i = 0; i < expr.size(); ++i) {
            const char ch = expr[i];
            if (ch != '+' && ch != '-' && ch != '*' && ch != '/') {
                continue;
            }

            size_t prev = i;
            while (prev > 0 && std::isspace(static_cast<unsigned char>(expr[prev - 1]))) {
                --prev;
            }
            size_t next = i + 1;
            while (next < expr.size() && std::isspace(static_cast<unsigned char>(expr[next]))) {
                ++next;
            }

            // A '*' immediately before an operand is pointer dereference,
            // not a binary multiplication.
            if (ch == '*' && (prev == 0 || expr[prev - 1] == '(' ||
                              expr[prev - 1] == '+' || expr[prev - 1] == '-' ||
                              expr[prev - 1] == '*' || expr[prev - 1] == '/')) {
                continue;
            }

            // A leading sign, or a sign following another operator or an
            // opening parenthesis, is unary.
            if ((ch == '+' || ch == '-') &&
                (prev == 0 || expr[prev - 1] == '(' || expr[prev - 1] == '+' ||
                 expr[prev - 1] == '-' || expr[prev - 1] == '*' ||
                 expr[prev - 1] == '/')) {
                continue;
            }

            // Avoid treating an exponent sign as a binary operator.
            if ((ch == '+' || ch == '-') && next > i + 1 &&
                i > 0 && (expr[i - 1] == 'e' || expr[i - 1] == 'E')) {
                continue;
            }

            ++count;
        }
        return count;
    };

    if (binaryOperatorCount(la.assignmentRHS) > 1) {
        return false;
    }

    // Check for slice operations: single input array with simple array access (possibly with offset)
    // These should be handled by SliceMatchers, not ElementwiseMatchers
    if (paramOrder.size() == 1) {
        std::string rhs = la.assignmentRHS;
        // If RHS is just an array access (with possible offset), it's likely a slice operation
        size_t bracketPos = rhs.find('[');
        if (bracketPos != std::string::npos) {
            // Check if it's a simple array access pattern
            std::string arrayPart = rhs.substr(0, bracketPos);
            if (arrayPart == paramOrder[0]) {  // RHS starts with the input array name
                // Check if there's arithmetic after the array access
                size_t bracketEnd = rhs.find(']', bracketPos);
                if (bracketEnd != std::string::npos) {
                    // If there's arithmetic after the closing bracket, it's not a simple slice
                    std::string afterBracket = rhs.substr(bracketEnd + 1);
                    if (afterBracket.find('+') != std::string::npos ||
                        afterBracket.find('-') != std::string::npos ||
                        afterBracket.find('*') != std::string::npos ||
                        afterBracket.find('/') != std::string::npos) {
                        // This is an elementwise operation with arithmetic, not a slice
                    } else {
                        // This looks like a slice operation: output[i] = input[offset + i]
                        return false;  // Let SliceMatchers handle this
                    }
                } else {
                    // This looks like a slice operation: output[i] = input[offset + i]
                    return false;  // Let SliceMatchers handle this
                }
            }
        }
    }

    // Detect operation type
    op.type = OperationType::ELEMENTWISE_OP;
    op.outputArray = outName;
    op.inputArrays = paramOrder;

    // Check for special operations before parsing RHS
    bool isMaxPool = false;
    for (const auto& loop : la.nest) {
        for (const auto& stmt : loop.bodyStatements) {
            if (stmt.find("max") != std::string::npos || stmt.find("Max") != std::string::npos ||
                stmt.find("vmax") != std::string::npos || stmt.find("vfmax") != std::string::npos) {
                isMaxPool = true;
                break;
            }
        }
        if (isMaxPool) break;
    }
    if (isMaxPool) {
        op.type = OperationType::MAXPOOL;
        return true;
    }

    // Parse assignmentRHS for additional array names not captured by memoryAccesses
    std::set<std::string> additionalRhsArrays;
    std::string rhsStr = la.assignmentRHS;
    size_t pos2 = 0;
    while ((pos2 = rhsStr.find('[', pos2)) != std::string::npos) {
        // Find the array name before '['
        size_t start = pos2;
        while (start > 0 && (isalnum(rhsStr[start-1]) || rhsStr[start-1] == '_')) start--;
        std::string arr = rhsStr.substr(start, pos2 - start);
        if (!arr.empty() && arr != outName && std::find(op.inputArrays.begin(), op.inputArrays.end(), arr) == op.inputArrays.end()) {
            additionalRhsArrays.insert(arr);
        }
        pos2++;
    }
    for (const auto& arr : additionalRhsArrays) {
        op.inputArrays.push_back(arr);
    }

    auto hasPointerDerefToken = [&](const std::string& expr, const std::string& var) -> bool {
        if (var.empty()) return false;
        const std::string token = "*" + var;
        size_t pos = expr.find(token);
        while (pos != std::string::npos) {
            const size_t after = pos + token.size();
            // Treat '*var[' as multiplication by indexed tensor, not pointer dereference.
            if (after >= expr.size() || expr[after] != '[') {
                return true;
            }
            pos = expr.find(token, pos + 1);
        }
        return false;
    };

    // Check if any input is a known scalar (from function params)
    for (const auto& input : paramOrder) {
        bool isFunctionScalar = (std::find(scalars.begin(), scalars.end(), input) != scalars.end());

        bool hasVariableIndexAccess = false;
        for (const auto& acc : la.memoryAccesses) {
            if (acc.arrayName != input) continue;
            for (const auto& idxExpr : acc.indexExpressions) {
                for (const auto& loop : la.nest) {
                    if (!loop.var.empty() && idxExpr.find(loop.var) != std::string::npos) {
                        if (idxExpr.find("[") != std::string::npos) {
                            // llvm::errs() logs that it skipped Gather/Scatter.
                            // The analyzer reads it but doesn't pass it to ELEMENTWISE_OP vectorizer.
                            hasVariableIndexAccess = false;
                        } else {
                            hasVariableIndexAccess = true;
                            break;
                        }
                    }
                }
                if (hasVariableIndexAccess) break;
            }
            if (hasVariableIndexAccess) break;
        }
        
        // Check if it appears without indices in RHS (scalar access via dereference)
        bool hasNoIndices = (rhsCompact.find(input + "[") == std::string::npos) &&
                    (!hasPointerDerefToken(rhsCompact, input));

        // Check if it's a 1-element tensor accessed only at constant index [0],
        // with NO variable-index access like arr[i].  Pattern: scalar_tensor[0].
        bool isConstantIndexedScalar = false;
        if (!hasNoIndices && rhsCompact.find(input + "[0]") != std::string::npos) {
            if (!hasVariableIndexAccess) isConstantIndexedScalar = true;
        }

        if (isFunctionScalar || hasNoIndices || isConstantIndexedScalar) {
            op.isScalarOp = true;
            op.scalarVar = input;
            // Set access type
            if (hasPointerDerefToken(rhsCompact, input)) {
                op.scalarAccessType = "*";
            } else if (rhsCompact.find(input + "[0]") != std::string::npos) {
                op.scalarAccessType = "[0]";
            } else {
                op.scalarAccessType = "";
            }
        }
    }

    // Also check for scalar operands that appear in RHS but are not arrays
    if (!op.isScalarOp) {
        std::string rhs = la.assignmentRHS;
        // Remove array accesses to find scalar variables
        std::string cleanRhs = rhs;
        size_t bracketStart;
        while ((bracketStart = cleanRhs.find('[')) != std::string::npos) {
            size_t bracketEnd = cleanRhs.find(']', bracketStart);
            if (bracketEnd != std::string::npos) {
                cleanRhs.erase(bracketStart, bracketEnd - bracketStart + 1);
            } else {
                break;
            }
        }
        
        // Now check for scalar variables in the cleaned RHS
        for (const auto& scalar : scalars) {
            if (cleanRhs.find(scalar) != std::string::npos &&
                (paramOrder.empty() || std::find(paramOrder.begin(), paramOrder.end(), scalar) == paramOrder.end())) {
                op.isScalarOp = true;
                op.scalarVar = scalar;
                op.scalarAccessType = "";
                break;
            }
        }
    }

    // A one-element pointer is emitted by onnx2c as a dereference (for example
    // `*A + B[i]` or `A[i] * *B`) and therefore is not found by the bracketed
    // array scan above.  Recover it as the scalar operand, but do not confuse
    // ordinary binary multiplication (`A * B`) with a dereference.
    if (!op.isScalarOp) {
        const std::string &expr = la.assignmentRHS;
        for (size_t i = 0; i < expr.size(); ++i) {
            if (expr[i] != '*') continue;

            size_t nameStart = i + 1;
            while (nameStart < expr.size() &&
                   std::isspace(static_cast<unsigned char>(expr[nameStart]))) {
                ++nameStart;
            }
            if (nameStart >= expr.size() ||
                !(std::isalpha(static_cast<unsigned char>(expr[nameStart])) ||
                  expr[nameStart] == '_')) {
                continue;
            }

            size_t previous = i;
            while (previous > 0 &&
                   std::isspace(static_cast<unsigned char>(expr[previous - 1]))) {
                --previous;
            }
            if (previous > 0) {
                const char preceding = expr[previous - 1];
                if (std::isalnum(static_cast<unsigned char>(preceding)) ||
                    preceding == '_' || preceding == ']' || preceding == ')') {
                    continue;
                }
            }

            size_t nameEnd = nameStart + 1;
            while (nameEnd < expr.size() &&
                   (std::isalnum(static_cast<unsigned char>(expr[nameEnd])) ||
                    expr[nameEnd] == '_')) {
                ++nameEnd;
            }
            const std::string scalarName = expr.substr(nameStart, nameEnd - nameStart);
            if (scalarName != outName &&
                std::find(op.inputArrays.begin(), op.inputArrays.end(), scalarName) ==
                    op.inputArrays.end()) {
                op.isScalarOp = true;
                op.scalarVar = scalarName;
                op.scalarAccessType = "*";
                break;
            }
        }
    }

    // Standard element-wise operations
    if (la.assignmentRHS.find('+') != std::string::npos) op.elementWiseOp = "+";
    else if (la.assignmentRHS.find('/') != std::string::npos) op.elementWiseOp = "/";
    else if (la.assignmentRHS.find('*') != std::string::npos) op.elementWiseOp = "*";
    else if (la.assignmentRHS.find('-') != std::string::npos) op.elementWiseOp = "-";

    // Special case: binary operation with literal scalar (e.g., input[i] + 1.0f)
    // If we have a binary operation and only one input array, check for literal scalar
    if (!op.elementWiseOp.empty() && paramOrder.size() == 1 && !op.isScalarOp) {
        std::string rhs = la.assignmentRHS;
        
        // Look for floating point literals (e.g., 1.0f, 2.5, 0.5f)
        // Simple check for numbers with optional decimal and 'f' suffix
        size_t foundLiteral = std::string::npos;
        std::string literalValue;
        
        // Check for float literals like 1.0f, 2.5f, etc.
        size_t fPos = rhs.find('f');
        if (fPos != std::string::npos && fPos > 0) {
            // Look backwards for the number
            size_t start = fPos;
            while (start > 0 && (isdigit(rhs[start-1]) || rhs[start-1] == '.')) start--;
            if (start < fPos) {
                literalValue = rhs.substr(start, fPos - start + 1);
                foundLiteral = start;
            }
        }
        
        // If no 'f' suffix found, look for decimal numbers like 1.0, 2.5
        if (foundLiteral == std::string::npos) {
            size_t dotPos = rhs.find('.');
            if (dotPos != std::string::npos) {
                size_t start = dotPos;
                while (start > 0 && isdigit(rhs[start-1])) start--;
                size_t end = dotPos + 1;
                while (end < rhs.length() && isdigit(rhs[end])) end++;
                if (end > dotPos + 1) {  // Has digits after decimal
                    literalValue = rhs.substr(start, end - start);
                    foundLiteral = start;
                }
            }
        }
        
        // Check for integer literals that could be scalars (like 1, 2)
        if (foundLiteral == std::string::npos) {
            for (size_t i = 0; i < rhs.length(); ++i) {
                if (isdigit(rhs[i]) && (i == 0 || !isalnum(rhs[i-1]))) {
                    size_t start = i;
                    while (i < rhs.length() && isdigit(rhs[i])) i++;
                    if (i > start) {
                        literalValue = rhs.substr(start, i - start);
                        foundLiteral = start;
                        // Convert to float format for consistency
                        literalValue += ".0f";
                        break;
                    }
                }
            }
        }
        
        // If we found a literal and it's not part of an array index, treat it as a scalar
        if (foundLiteral != std::string::npos) {
            // Make sure it's not inside brackets (array index)
            bool inBrackets = false;
            for (size_t i = 0; i < foundLiteral; ++i) {
                if (rhs[i] == '[') inBrackets = true;
                if (rhs[i] == ']') inBrackets = false;
            }
            
            if (!inBrackets) {
                op.isScalarOp = true;
                op.scalarVar = literalValue;
                op.scalarAccessType = "";  // Direct literal value
            }
        }
    }

    return true;
}