#include "matchers/SigmoidMatchers.h"
#include "matchers/DetectorUtils.h"
#include "core/pattern_detector.h" // For OperationAnalysis and LoopPatternAnalysis definitions
#include <algorithm>
#include <set>
#include <cctype>
#include <unordered_map>

SigmoidMatchers::SigmoidMatchers() {}

bool SigmoidMatchers::match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) {
    return detectSigmoid(la, op, scalars);
}

std::string SigmoidMatchers::getName() const {
    return "SigmoidMatchers";
}

bool SigmoidMatchers::detectSigmoid(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    // Sigmoid pattern: 1 / (1 + exp(-X))
    bool hasExpFunc = (la.assignmentRHS.find("exp") != std::string::npos);
    bool isSigmoidPattern = (hasExpFunc &&
                             la.assignmentRHS.find('/') != std::string::npos &&
                             la.assignmentRHS.find('+') != std::string::npos &&
                             la.assignmentRHS.find('-') != std::string::npos); // exp(-X) has negation

    if (!isSigmoidPattern) {
        return false;
    }

    // Make sure it's not SiLU (which also has sigmoid components but with multiplication)
    bool isSiLUPattern = (isSigmoidPattern && la.assignmentRHS.find('*') != std::string::npos);
    if (isSiLUPattern) {
        return false; // Let SiLUMatchers handle this
    }

    auto trim = [](const std::string& s) -> std::string {
        size_t b = 0, e = s.size();
        while (b < e && std::isspace((unsigned char)s[b])) ++b;
        while (e > b && std::isspace((unsigned char)s[e - 1])) --e;
        return s.substr(b, e - b);
    };

    auto isIdentifier = [](const std::string& s) -> bool {
        if (s.empty()) return false;
        if (!(std::isalpha((unsigned char)s[0]) || s[0] == '_')) return false;
        for (char c : s) {
            if (!(std::isalnum((unsigned char)c) || c == '_')) return false;
        }
        return true;
    };

    auto hasWord = [](const std::string& hay, const std::string& needle) -> bool {
        if (needle.empty()) return false;
        size_t pos = hay.find(needle);
        while (pos != std::string::npos) {
            bool leftOk = (pos == 0) || (!std::isalnum((unsigned char)hay[pos - 1]) && hay[pos - 1] != '_');
            size_t endPos = pos + needle.size();
            bool rightOk = (endPos >= hay.size()) || (!std::isalnum((unsigned char)hay[endPos]) && hay[endPos] != '_');
            if (leftOk && rightOk) return true;
            pos = hay.find(needle, pos + 1);
        }
        return false;
    };

    // Build local assignment map from loop body statements (e.g., phys = i4 * 2)
    std::unordered_map<std::string, std::string> localAssigns;
    for (const auto& loop : la.nest) {
        for (const auto& stmtRaw : loop.bodyStatements) {
            std::string stmt = trim(stmtRaw);
            if (stmt.empty()) continue;
            if (stmt.back() == ';') stmt.pop_back();
            size_t eq = stmt.find('=');
            if (eq == std::string::npos) continue;
            if ((eq > 0 && stmt[eq - 1] == '=') || (eq + 1 < stmt.size() && stmt[eq + 1] == '=')) continue;

            std::string lhs = trim(stmt.substr(0, eq));
            std::string rhs = DetectorUtils::normalizeIndexExpr(trim(stmt.substr(eq + 1)));

            size_t sp = lhs.find_last_of(" \t*&");
            std::string var = (sp == std::string::npos) ? lhs : lhs.substr(sp + 1);
            var = trim(var);
            if (!var.empty() && isIdentifier(var) && !rhs.empty()) {
                localAssigns[var] = rhs;
            }
        }
    }

    auto resolveAlias = [&](const std::string& expr) -> std::string {
        std::string cur = DetectorUtils::normalizeIndexExpr(expr);
        for (int i = 0; i < 4 && isIdentifier(cur); ++i) {
            auto it = localAssigns.find(cur);
            if (it == localAssigns.end()) break;
            cur = DetectorUtils::normalizeIndexExpr(it->second);
        }
        return cur;
    };

    // Find output array
    std::string outName;
    bool outputIsIndexed = false;
    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) {
            outName = acc.arrayName;
            for (const auto& idx : acc.indexExpressions) {
                std::string normIdx = DetectorUtils::normalizeIndexExpr(idx);
                if (hasWord(normIdx, la.loopVar)) {
                    outputIsIndexed = true;
                    break;
                }
                std::string resolved = resolveAlias(normIdx);
                if (hasWord(resolved, la.loopVar)) {
                    outputIsIndexed = true;
                    break;
                }
            }
        }
    }
    if (!outputIsIndexed || outName.empty()) {
        return false;
    }

    // For activation functions, only get ONE input array (the X in sigmoid)
    std::vector<std::string> paramOrder;
    for (const auto& acc : la.memoryAccesses) {
        if (!acc.isWrite && !acc.arrayName.empty() && !acc.indexExpressions.empty()) {
            if (std::find(paramOrder.begin(), paramOrder.end(), acc.arrayName) == paramOrder.end()) {
                paramOrder.push_back(acc.arrayName);
                break;  // Only take the first input array!
            }
        }
    }

    // Fallback: handle temp input variable pattern, e.g., v = Xs[...]; Y[...] = 1/(1+exp(-v))
    if (paramOrder.empty()) {
        size_t expPos = la.assignmentRHS.find("exp(-");
        if (expPos != std::string::npos) {
            size_t varStart = expPos + 5;
            size_t varEnd = varStart;
            while (varEnd < la.assignmentRHS.size() && (std::isalnum((unsigned char)la.assignmentRHS[varEnd]) || la.assignmentRHS[varEnd] == '_')) {
                ++varEnd;
            }
            std::string tempVar = la.assignmentRHS.substr(varStart, varEnd - varStart);
            auto it = localAssigns.find(tempVar);
            if (it != localAssigns.end()) {
                std::string rhs = it->second;
                size_t lb = rhs.find('[');
                if (lb != std::string::npos) {
                    std::string arr = trim(rhs.substr(0, lb));
                    if (!arr.empty() && isIdentifier(arr)) {
                        paramOrder.push_back(arr);
                    }
                }
            }
        }
    }

    if (paramOrder.empty()) {
        return false;
    }

    // Set operation details
    op.type = OperationType::SIGMOID;
    op.outputArray = outName;
    op.inputArrays = paramOrder;
    op.elementWiseOp = "sigmoid";
    op.isSigmoid = true;

    return true;
}