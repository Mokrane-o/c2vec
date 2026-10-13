#include "matchers/DetectorUtils.h"
#include <algorithm>
#include <set>
#include <cctype>

// Trim helpers
static inline std::string trim_str(const std::string &s) {
    size_t a = 0;
    while (a < s.size() && isspace((unsigned char)s[a])) ++a;
    size_t b = s.size();
    while (b > a && isspace((unsigned char)s[b-1])) --b;
    return s.substr(a, b - a);
}

// Normalize an index expression: trim, remove redundant outer parentheses, collapse spaces
std::string DetectorUtils::normalizeIndexExpr(const std::string &expr) {
    std::string s = expr;
    bool changed = true;
    while (changed) {
        changed = false;
        s = trim_str(s);
        if (s.size() >= 2 && s.front() == '(' && s.back() == ')') {
            // Basic matching: ensure parentheses enclose the whole expression
            int depth = 0;
            bool ok = true;
            for (size_t i = 0; i < s.size(); ++i) {
                if (s[i] == '(') ++depth;
                else if (s[i] == ')') --depth;
                if (depth == 0 && i + 1 < s.size()) { ok = false; break; }
            }
            if (ok) { s = s.substr(1, s.size() - 2); changed = true; }
        }
    }
    // Collapse whitespace
    std::string out;
    bool lastSpace = false;
    for (char c : s) {
        if (isspace((unsigned char)c)) {
            if (!lastSpace) { out.push_back(' '); lastSpace = true; }
        } else { out.push_back(c); lastSpace = false; }
    }
    // Remove simple "+ 0" and "- 0" patterns
    size_t pos = 0;
    while ((pos = out.find("+ 0", pos)) != std::string::npos) out.erase(pos, 3);
    pos = 0;
    while ((pos = out.find("- 0", pos)) != std::string::npos) out.erase(pos, 3);
    return trim_str(out);
}

void DetectorUtils::extractStrideAndPad(const LoopPatternAnalysis &la, const std::string& var, std::string &stride, std::string &pad) {
    stride = "1";
    pad = "0";

    auto trimLocal = [](const std::string& s) {
        size_t b = 0, e = s.size();
        while (b < e && isspace((unsigned char)s[b])) ++b;
        while (e > b && isspace((unsigned char)s[e - 1])) --e;
        return s.substr(b, e - b);
    };
    auto extractVarName = [&](const std::string& lhsRaw) {
        std::string lhs = trimLocal(lhsRaw);
        size_t pos = lhs.find_last_of(" \t*&");
        if (pos == std::string::npos) return lhs;
        return trimLocal(lhs.substr(pos + 1));
    };
    auto appearsInConvExprs = [&](const std::string& name) {
        if (name.empty()) return false;
        for (const auto& acc : la.memoryAccesses) {
            for (const auto& idx : acc.indexExpressions) {
                if (DetectorUtils::isVarPresent(idx, name)) return true;
            }
        }
        for (const auto& loop : la.nest) {
            for (const auto& stmt : loop.bodyStatements) {
                if (DetectorUtils::isVarPresent(stmt, name)) return true;
            }
        }
        return false;
    };
    
    // Find the loop corresponding to the variable
    const LoopPatternAnalysis::LoopInfo* targetLoop = nullptr;
    for (const auto& loop : la.nest) {
        if (loop.var == var) {
            targetLoop = &loop;
            break;
        }
    }
    if (!targetLoop) return;
    
    // Extract from loop initialization (e.g., oh = -pad)
    if (targetLoop->init.find('-') != std::string::npos) {
        size_t dash = targetLoop->init.find('-');
        std::string p = targetLoop->init.substr(dash + 1);
        p.erase(0, p.find_first_not_of(" "));
        pad = p;
    }

    // If direct init-based pad extraction failed, try companion alias init
    // pattern from compact ONNX2C loops: for (o0=0, i0=-1; ... o0++, i0+=2)
    if (pad == "0" && targetLoop->init.find(',') != std::string::npos) {
        size_t start = 0;
        while (start < targetLoop->init.size()) {
            size_t comma = targetLoop->init.find(',', start);
            std::string part = trimLocal(targetLoop->init.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            size_t eq = part.find('=');
            if (eq != std::string::npos) {
                std::string lhs = extractVarName(part.substr(0, eq));
                std::string rhs = trimLocal(part.substr(eq + 1));
                if (!lhs.empty() && lhs != var && appearsInConvExprs(lhs) && !rhs.empty() && rhs[0] == '-') {
                    std::string p = trimLocal(rhs.substr(1));
                    if (DetectorUtils::isNumeric(p)) {
                        pad = p;
                        break;
                    }
                }
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    }
    
    // Extract stride from step (e.g., oh += stride)
    size_t plusEq = targetLoop->step.find("+=");
    if (plusEq != std::string::npos) {
        stride = targetLoop->step.substr(plusEq + 2);
        stride.erase(0, stride.find_first_not_of(" "));
        stride.erase(stride.find_last_not_of(" ") + 1);
    } else if (targetLoop->step.find(',') != std::string::npos) {
        // Companion alias increment pattern: o0++, i0+=2
        size_t start = 0;
        while (start < targetLoop->step.size()) {
            size_t comma = targetLoop->step.find(',', start);
            std::string part = trimLocal(targetLoop->step.substr(start, comma == std::string::npos ? std::string::npos : comma - start));
            size_t pe = part.find("+=");
            if (pe != std::string::npos) {
                std::string lhs = extractVarName(part.substr(0, pe));
                std::string rhs = trimLocal(part.substr(pe + 2));
                if (!lhs.empty() && lhs != var && appearsInConvExprs(lhs) && DetectorUtils::isNumeric(rhs)) {
                    stride = rhs;
                    break;
                }
            }
            if (comma == std::string::npos) break;
            start = comma + 1;
        }
    } else {
        // Fallback: search for stride patterns in body statements
        for (const auto& loop : la.nest) {
            for (const auto& stmt : loop.bodyStatements) {
                // Search for var * STRIDE
                size_t mult = stmt.find("*");
                if (mult != std::string::npos && 
                    (stmt.find(var + " *") != std::string::npos || stmt.find(var + "*") != std::string::npos)) {
                    std::string s = stmt.substr(stmt.find("*") + 1);
                    size_t semi = s.find(";");
                    if (semi != std::string::npos) s = s.substr(0, semi);
                    size_t plus = s.find("+");
                    if (plus != std::string::npos) s = s.substr(0, plus);
                    size_t minus = s.find("-");
                    if (minus != std::string::npos) s = s.substr(0, minus);
                    
                    s.erase(0, s.find_first_not_of(" "));
                    s.erase(s.find_last_not_of(" ") + 1);
                    if (!s.empty() && s.find('[') == std::string::npos) {
                        stride = s;
                        break;
                    }
                }
                
                // Search for var * s - PAD
                size_t minus = stmt.find("-");
                if (minus != std::string::npos && stmt.find(var) != std::string::npos) {
                    std::string p = stmt.substr(minus + 1);
                    size_t semi = p.find(";");
                    if (semi != std::string::npos) p = p.substr(0, semi);
                    size_t plus = p.find("+");
                    if (plus != std::string::npos) p = p.substr(0, plus);
                    
                    p.erase(0, p.find_first_not_of(" "));
                    p.erase(p.find_last_not_of(" ") + 1);
                    if (!p.empty() && p.find('[') == std::string::npos && p.find('(') == std::string::npos) {
                        pad = p;
                    }
                }
            }
            if (stride != "1") break;
        }
    }

    // Fallback 3: detect stride from AST-extracted indexCoeffs in memory accesses.
    // Example: input[b][c][o0*2+kh][o1*2+kw] has coeff{o1→"2"} on dimension 3,
    // which is the stride of the o1 (output-width) loop over the input.
    if (stride == "1") {
        for (const auto& acc : la.memoryAccesses) {
            for (size_t dim = 0; dim < acc.indexCoeffs.size(); ++dim) {
                const auto& coeffMap = acc.indexCoeffs[dim];
                auto it = coeffMap.find(var);
                if (it != coeffMap.end() && !it->second.empty() && it->second != "1") {
                    std::string c = it->second;
                    c.erase(0, c.find_first_not_of(" "));
                    if (!c.empty()) c.erase(c.find_last_not_of(" ") + 1);
                    if (!c.empty() && isNumeric(c)) {
                        int cv = 0;
                        try { cv = std::stoi(c); } catch (...) {}
                        if (cv > 1) { stride = c; break; }
                    }
                }
            }
            if (stride != "1") break;
        }
    }

    // Fallback 4: scan index expression strings for "var * N" or "N * var" patterns.
    // Handles cases where indexCoeffs is unavailable but the text carries stride info.
    if (stride == "1") {
        for (const auto& acc : la.memoryAccesses) {
            for (const auto& idx : acc.indexExpressions) {
                size_t pos = idx.find(var);
                while (pos != std::string::npos) {
                    // Word-boundary check: avoid matching "ow" inside "row"
                    bool leftOk  = (pos == 0 ||
                                    (!isalnum((unsigned char)idx[pos - 1]) && idx[pos - 1] != '_'));
                    bool rightOk = (pos + var.size() >= idx.size() ||
                                    (!isalnum((unsigned char)idx[pos + var.size()]) &&
                                     idx[pos + var.size()] != '_'));
                    if (leftOk && rightOk) {
                        // Check "var * N"
                        size_t r = pos + var.size();
                        while (r < idx.size() && isspace((unsigned char)idx[r])) r++;
                        if (r < idx.size() && idx[r] == '*') {
                            r++;
                            while (r < idx.size() && isspace((unsigned char)idx[r])) r++;
                            size_t ne = r;
                            while (ne < idx.size() && isdigit((unsigned char)idx[ne])) ne++;
                            if (ne > r) {
                                std::string s = idx.substr(r, ne - r);
                                int sv = 0;
                                try { sv = std::stoi(s); } catch (...) {}
                                if (sv > 1) { stride = s; break; }
                            }
                        }
                        // Check "N * var"
                        if (pos > 0) {
                            size_t l = pos;
                            while (l > 0 && isspace((unsigned char)idx[l - 1])) l--;
                            if (l > 0 && idx[l - 1] == '*') {
                                l--;
                                while (l > 0 && isspace((unsigned char)idx[l - 1])) l--;
                                size_t ls = l;
                                while (ls > 0 && isdigit((unsigned char)idx[ls - 1])) ls--;
                                if (l > ls) {
                                    std::string s = idx.substr(ls, l - ls);
                                    int sv = 0;
                                    try { sv = std::stoi(s); } catch (...) {}
                                    if (sv > 1) { stride = s; break; }
                                }
                            }
                        }
                    }
                    pos = idx.find(var, pos + 1);
                }
                if (stride != "1") break;
            }
            if (stride != "1") break;
        }
    }
}

void DetectorUtils::extractKernelSize(const LoopPatternAnalysis &la, const std::string& weightArray, std::string &kernelH, std::string &kernelW) {
    if (weightArray.empty()) return;
    
    // Look for weight array accesses and parse the indexing to find kernel dimensions
    for (const auto& acc : la.memoryAccesses) {
        if (acc.arrayName == weightArray && !acc.indexExpressions.empty()) {
            // Look for patterns like ((oc * in_c + ic) * KH + kh) * KW + kw
            // or similar nested multiplications
            std::string idx = DetectorUtils::normalizeIndexExpr(acc.indexExpressions[0]); // Usually the flattened index
            
            // Find all numbers multiplied with kernel variables
            std::set<std::string> kernelVars = {"kh", "kw", "k0", "k1"};
            std::map<std::string, std::string> varToSize;
            
            // Simple regex-like parsing for * KH patterns
            size_t pos = 0;
            while ((pos = idx.find('*', pos)) != std::string::npos) {
                size_t start = pos + 1;
                // Skip spaces
                while (start < idx.size() && idx[start] == ' ') start++;
                
                // Find the end of the number or variable
                size_t end = start;
                while (end < idx.size() && (isdigit(idx[end]) || idx[end] == '.')) end++;
                
                if (end > start) {
                    std::string coeff = idx.substr(start, end - start);
                    // Check if this coefficient is followed by a kernel variable
                    size_t afterCoeff = end;
                    while (afterCoeff < idx.size() && idx[afterCoeff] == ' ') afterCoeff++;
                    
                    // Look for + kh or + kw after this
                    for (const auto& kv : kernelVars) {
                        size_t kvPos = idx.find(" + " + kv, afterCoeff);
                        if (kvPos != std::string::npos) {
                            if (kv == "kh" || kv == "k0") kernelH = coeff;
                            else if (kv == "kw" || kv == "k1") kernelW = coeff;
                            break;
                        }
                    }
                }
                pos = end;
            }
            
            // If we found kernel sizes, break
            if (!kernelH.empty() || !kernelW.empty()) break;
        }
    }
    
    // Fallback to defaults
    if (kernelH.empty()) kernelH = "3";
    if (kernelW.empty()) kernelW = "3";
}

std::string DetectorUtils::detectDataLayout(const LoopPatternAnalysis &la) {
    // Default to NCHW (most common in neural networks)
    std::string layout = "NCHW";
    
    if (la.nest.size() < 4) return layout; // Need at least 4D to determine layout
    
    // Analyze memory access patterns to infer layout
    // In NCHW: weight access often [oc][ic][kh][kw] - channels are adjacent dimensions
    // In NHWC: weight access often [kh][kw][ic][oc] - spatial dims come first
    
    // Look for weight arrays (typically have 4 indices in convolution)
    std::vector<const LoopPatternAnalysis::MemoryAccess*> weightAccesses;
    for (const auto& acc : la.memoryAccesses) {
        if (!acc.isWrite && acc.indexExpressions.size() == 4) {
            // Check if this looks like a weight access (varies with kernel dimensions)
            bool hasKernelDim = false;
            for (const auto& idx : acc.indexExpressions) {
                if (idx.find("kh") != std::string::npos || idx.find("kw") != std::string::npos ||
                    idx.find("k0") != std::string::npos || idx.find("k1") != std::string::npos) {
                    hasKernelDim = true;
                    break;
                }
            }
            if (hasKernelDim) {
                weightAccesses.push_back(&acc);
            }
        }
    }
    
    if (weightAccesses.empty()) return layout; // Can't determine without weight accesses
    
    // Analyze the most common weight access pattern
    std::map<std::string, int> dimPatterns;
    for (const auto& acc : weightAccesses) {
        // Check which dimensions vary together
        bool variesWithSpatial = false;
        bool variesWithChannel = false;
        
        for (size_t i = 0; i < acc->indexExpressions.size(); ++i) {
            const std::string& idx = acc->indexExpressions[i];
            
            // Check if this dimension varies with spatial loops (h, w, oh, ow, etc.)
            bool hasSpatialVar = false;
            for (const auto& loop : la.nest) {
                if ((loop.var.find('h') != std::string::npos || loop.var.find('w') != std::string::npos ||
                     loop.var == "oh" || loop.var == "ow" || loop.var == "ih" || loop.var == "iw") &&
                    idx.find(loop.var) != std::string::npos) {
                    hasSpatialVar = true;
                    break;
                }
            }
            
            if (hasSpatialVar) {
                if (i < 2) variesWithSpatial = true; // Early dimensions vary with spatial
            } else {
                if (i >= 2) variesWithChannel = true; // Later dimensions are channel-related
            }
        }
        
        // Classify the pattern
        if (variesWithSpatial && !variesWithChannel) {
            dimPatterns["NHWC"]++;
        } else if (!variesWithSpatial && variesWithChannel) {
            dimPatterns["NCHW"]++;
        }
    }
    
    // Return the most common pattern
    if (dimPatterns["NHWC"] > dimPatterns["NCHW"]) {
        layout = "NHWC";
    }
    
    return layout;
}

bool DetectorUtils::isAccumulation(const LoopPatternAnalysis &la) {
    // Check if the output access contains the innermost loop variable
    // This indicates accumulation/reduction over that dimension
    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite && !acc.indexExpressions.empty()) {
            for (const auto& idx : acc.indexExpressions) {
                if (idx.find(la.loopVar) != std::string::npos) {
                    return false; // Output varies with reduction dimension
                }
            }
        }
    }
    return true; // Output doesn't vary with reduction dimension = accumulation
}

bool DetectorUtils::isVarPresent(const std::string& expr, const std::string& var) {
    size_t pos = expr.find(var);
    while (pos != std::string::npos) {
        char before = (pos == 0) ? ' ' : expr[pos-1];
        char after = (pos + var.length() >= expr.length()) ? ' ' : expr[pos + var.length()];
        
        auto isIdChar = [](char c) { return isalnum(c) || c == '_'; };
        
        if (!isIdChar(before) && !isIdChar(after)) return true;
        
        pos = expr.find(var, pos + 1);
    }
    return false;
}

void DetectorUtils::detectArrayStrides(const LoopPatternAnalysis &la, 
                                       const std::map<std::string, std::vector<std::string>> &arrayDims,
                                       std::map<std::string, std::vector<std::string>> &outStrides) {
    // Enhanced stride detection: 
    // 1. Try to infer from explicit * patterns in index expressions
    // 2. For multi-dimensional arrays, compute strides from arrayDims and map to index variables
    
    // First pass: explicit patterns
    std::map<std::string, std::vector<std::string>> explicitStrides;
    for (const auto &acc : la.memoryAccesses) {
        if (acc.arrayName.empty() || acc.indexExpressions.empty()) continue;

        // Build local assignment map by scanning loop bodies for simple "var = expr" or "type var = expr" patterns
        std::map<std::string, std::string> localAssigns;
        for (const auto &loop : la.nest) {
            for (const auto &stmt : loop.bodyStatements) {
                std::string s = trim_str(stmt);
                if (s.empty()) continue;
                // remove trailing semicolon
                if (s.back() == ';') s.pop_back();
                size_t eq = s.find('=');
                if (eq == std::string::npos) continue;
                std::string lhs = trim_str(s.substr(0, eq));
                std::string rhs = trim_str(s.substr(eq + 1));
                if (lhs.empty() || rhs.empty()) continue;
                // lhs may include a type: take last token
                size_t pos = lhs.find_last_of(" ");
                std::string var = (pos == std::string::npos) ? lhs : lhs.substr(pos + 1);
                if (!var.empty()) localAssigns[var] = rhs;
            }
        }

        std::vector<std::string> strides(acc.indexExpressions.size(), "1");

        for (size_t dim = 0; dim < acc.indexExpressions.size(); ++dim) {
            const std::string &idxRaw = acc.indexExpressions[dim];
            std::string idx = DetectorUtils::normalizeIndexExpr(idxRaw);

            // If the index is a temporary variable assigned earlier (e.g., phys), substitute its RHS
            if (!idx.empty() && localAssigns.find(idx) != localAssigns.end()) {
                idx = DetectorUtils::normalizeIndexExpr(localAssigns[idx]);
            }

            // First, try using AST-extracted coefficients if available
            if (dim < acc.indexCoeffs.size()) {
                const auto &coeffMap = acc.indexCoeffs[dim];
                for (const auto &loop : la.nest) {
                    const std::string &var = loop.var;
                    auto it = coeffMap.find(var);
                    if (it != coeffMap.end() && !it->second.empty() && isNumeric(it->second)) {
                        strides[dim] = it->second;
                        break;
                    }
                }
                if (strides[dim] != "1") continue; // found via AST
            }

            // Try to find patterns for any loop variable multiplied by a constant in source text
            for (const auto &loop : la.nest) {
                const std::string &var = loop.var;
                size_t pos = idx.find(var);
                while (pos != std::string::npos) {
                    // Look left for a number (CONST * var), handling parentheses and spaces
                    size_t l = pos;
                    while (l > 0 && (isspace((unsigned char)idx[l-1]) || idx[l-1] == '(')) --l;
                    size_t numEnd = l;
                    size_t numStart = l;
                    while (numStart > 0 && (isdigit((unsigned char)idx[numStart-1]) || idx[numStart-1]=='.')) --numStart;
                    if (numStart < numEnd) {
                        std::string tok = idx.substr(numStart, numEnd - numStart);
                        if (!tok.empty()) { strides[dim] = tok; break; }
                    }

                    // Look right for a number (var * CONST), handling parentheses and spaces
                    size_t r = pos + var.size();
                    while (r < idx.size() && (isspace((unsigned char)idx[r]) || idx[r] == ')')) ++r;
                    if (r < idx.size() && idx[r] == '*') {
                        ++r;
                        while (r < idx.size() && isspace((unsigned char)idx[r])) ++r;
                        size_t tokStart = r;
                        size_t tokEnd = r;
                        if (tokEnd < idx.size() && (isalpha((unsigned char)idx[tokEnd]) || idx[tokEnd] == '_')) {
                            ++tokEnd;
                            while (tokEnd < idx.size() && (isalnum((unsigned char)idx[tokEnd]) || idx[tokEnd] == '_')) ++tokEnd;
                        } else {
                            while (tokEnd < idx.size() && (isdigit((unsigned char)idx[tokEnd]) || idx[tokEnd]=='.')) ++tokEnd;
                        }
                        if (tokEnd > tokStart) {
                            std::string tok = idx.substr(tokStart, tokEnd - tokStart);
                            if (!tok.empty()) { strides[dim] = tok; break; }
                        }
                    }

                    // Not found at this occurrence, look for next occurrence
                    pos = idx.find(var, pos + 1);
                }

                if (strides[dim] != "1") break; // stride found for this dim
            }
        }

        // Only record explicit strides if we actually detected a non-default stride
        bool hasNonDefault = false;
        for (const auto &s : strides) if (s != "1") { hasNonDefault = true; break; }
        if (hasNonDefault) explicitStrides[acc.arrayName] = strides;
    }

    // Second pass: compute from arrayDims for arrays with multi-dimensional access
    // This handles cases like A[i][j] where stride comes from array layout
    std::map<std::string, std::vector<std::string>> computedStrides;
    for (const auto &acc : la.memoryAccesses) {
        if (acc.arrayName.empty() || acc.indexExpressions.empty()) continue;
        
        auto dimsIt = arrayDims.find(acc.arrayName);
        if (dimsIt != arrayDims.end() && !dimsIt->second.empty()) {
            // Compute row-major strides: innermost dimension has stride 1, then accumulate
            std::vector<std::string> layoutStrides(dimsIt->second.size());
            size_t accum = 1;
            for (int i = dimsIt->second.size() - 1; i >= 0; --i) {
                layoutStrides[i] = std::to_string(accum);
                try {
                    size_t dimSize = std::stoi(dimsIt->second[i]);
                    accum *= dimSize;
                } catch(...) { 
                    accum = 1; // fallback for symbolic dims
                }
            }
            computedStrides[acc.arrayName] = layoutStrides;
        }
    }

    // Merge results: prefer explicit over computed
    for (const auto &acc : la.memoryAccesses) {
        if (acc.arrayName.empty()) continue;
        
        auto expIt = explicitStrides.find(acc.arrayName);
        auto compIt = computedStrides.find(acc.arrayName);
        
        if (expIt != explicitStrides.end()) {
            outStrides[acc.arrayName] = expIt->second;
        } else if (compIt != computedStrides.end()) {
            // For computed strides, we need to map them to the index expression dimensions
            // Assume indexExpressions correspond to dimensions in order
            std::vector<std::string> mappedStrides(acc.indexExpressions.size(), "1");
            if (mappedStrides.size() <= compIt->second.size()) {
                for (size_t i = 0; i < mappedStrides.size(); ++i) {
                    mappedStrides[i] = compIt->second[i];
                }
            }
            outStrides[acc.arrayName] = mappedStrides;
        }
    }
}

bool DetectorUtils::detectAccumulatorInit(const LoopPatternAnalysis &la,
                                         size_t reductionLoopIdx,
                                         size_t colLoopIdx,
                                         std::string &accVar,
                                         std::string &accInitRHS) {
    accVar.clear();
    accInitRHS.clear();

    if (reductionLoopIdx >= la.nest.size() || colLoopIdx >= la.nest.size()) return false;

    // Find accumulator variable by looking for "+=" in the innermost (reduction) loop
    for (const auto &stmt : la.nest[reductionLoopIdx].bodyStatements) {
        size_t p = stmt.find("+=");
        if (p != std::string::npos) {
            std::string left = stmt.substr(0, p);
            left = trim_str(left);
            // take last token
            size_t w = left.find_last_of(" ");
            if (w != std::string::npos) left = left.substr(w+1);
            accVar = left;
            break;
        }
    }

    if (accVar.empty()) return false;

    // Determine loop variable names for reduction and column loops (if available)
    std::string reductionVar;
    std::string colVar;
    if (reductionLoopIdx < la.nest.size()) reductionVar = la.nest[reductionLoopIdx].var;
    if (colLoopIdx < la.nest.size()) colVar = la.nest[colLoopIdx].var;

    // First, look for an explicit initializer assignment to accVar in the col loop body
    for (const auto &stmt : la.nest[colLoopIdx].bodyStatements) {
        size_t eq = stmt.find("=");
        if (eq == std::string::npos) continue;
        std::string left = stmt.substr(0, eq);
        if (left.find(accVar) == std::string::npos) continue;
        std::string rhs = stmt.substr(eq + 1);
        rhs = trim_str(rhs);
        // remove trailing semicolon if present
        if (!rhs.empty() && rhs.back() == ';') rhs.pop_back();
        accInitRHS = trim_str(rhs);
        return true;
    }

    // If not found textually, try to detect initializer coming from a memory read
    // Search memory accesses for a read that likely corresponds to the accumulator's initial value.
    // Heuristic: find a read access that contains the column loop variable and does not contain the reduction var.
    for (const auto &acc : la.memoryAccesses) {
        if (acc.isWrite) continue;
        if (acc.arrayName.empty()) continue;
        bool hasCol = false;
        bool hasRed = false;
        for (const auto &idx : acc.indexExpressions) {
            if (!colVar.empty() && isVarPresent(idx, colVar)) hasCol = true;
            if (!reductionVar.empty() && isVarPresent(idx, reductionVar)) hasRed = true;
        }
        // Also consider AST-extracted coeffs: presence of colVar key
        for (const auto &cm : acc.indexCoeffs) {
            if (!colVar.empty() && cm.find(colVar) != cm.end()) hasCol = true;
            if (!reductionVar.empty() && cm.find(reductionVar) != cm.end()) hasRed = true;
        }

        if (hasCol && !hasRed) {
            // construct a simple textual representation of the memory access
            std::string repr = acc.arrayName;
            repr.push_back('[');
            for (size_t i = 0; i < acc.indexExpressions.size(); ++i) {
                if (i) repr.push_back(',');
                repr += normalizeIndexExpr(acc.indexExpressions[i]);
            }
            repr.push_back(']');
            accInitRHS = repr;
            return true;
        }
    }

    // No explicit initializer found, but accumulator variable exists — return true with empty RHS
    return true;
}

bool DetectorUtils::isNumeric(const std::string& str) {
    std::string s = trim_str(str);
    if (s.empty()) return false;
    size_t i = 0;
    if (s[0] == '+' || s[0] == '-') i = 1;
    bool hasDigit = false;
    for (; i < s.size(); ++i) {
        char c = s[i];
        if (isdigit((unsigned char)c)) { hasDigit = true; continue; }
        if (c == '.') continue;
        return false;
    }
    return hasDigit;
}