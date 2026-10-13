#include "matchers/ConvMatchers.h"
#include "matchers/DetectorUtils.h"
#include "core/pattern_detector.h" // For OperationAnalysis and LoopPatternAnalysis definitions
#include <algorithm>
#include <set>

ConvMatchers::ConvMatchers() {}

bool ConvMatchers::match(const LoopPatternAnalysis &la, const std::vector<std::string> &scalars, OperationAnalysis &op) {
    return detectConvolution(la, op, scalars);
}

std::string ConvMatchers::getName() const {
    return "ConvMatchers";
}

bool ConvMatchers::detectConvolution(const LoopPatternAnalysis &la, OperationAnalysis &op, const std::vector<std::string> &scalars) {
    // Convolution can have variable loop counts depending on implementation
    // Minimum: 4 loops (Batch, Channel, OutH, OutW) for 1x1 conv
    // Maximum: 7+ loops for full conv with kernel loops
    // Allow flexible nesting - look for spatial patterns rather than fixed depths

    if (la.nest.size() < 4) return false;

    // Check if it's a pure element-wise operation (all indices match exactly)
    // This prevents deep-nested element-wise ops (like 7D loops) from being misclassified as convolutions
    std::vector<std::string> referenceIndices;
    bool hasWrite = false;
    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) {
            referenceIndices = acc.indexExpressions;
            hasWrite = true;
            break;
        }
    }

    if (hasWrite && !referenceIndices.empty()) {
        bool mismatchFound = false;
        bool hasIndexedInput = false;
        for (const auto& acc : la.memoryAccesses) {
            if (!acc.isWrite && !acc.indexExpressions.empty()) {
                hasIndexedInput = true;
                if (acc.indexExpressions != referenceIndices) {
                    mismatchFound = true;
                    break;
                }
            }
        }
        // If we have indexed inputs and they all match the output indexing exactly,
        // then this is a pure element-wise operation, not a convolution.
        if (hasIndexedInput && !mismatchFound) {
            return false;
        }
    }

    // Check for explicit kernel loops (kh, kw, k0, k1 naming patterns)
    bool hasExplicitKernelLoops = false;
    for (const auto& loop : la.nest) {
        std::string var = loop.var;
        if ((var.find('k') == 0 && (var.length() == 2 || var.find("h") != std::string::npos || var.find("w") != std::string::npos)) ||
            var == "kh" || var == "kw" || var == "k0" || var == "k1") {
            hasExplicitKernelLoops = true;
            break;
        }
    }

    // Check for sliding window pattern (ih/iw computation from oh/ow + kernel offset)
    bool hasSlidingWindow = false;
    for (const auto& acc : la.memoryAccesses) {
        for (const auto& idx : acc.indexExpressions) {
            // Look for patterns like "oh + kh", "ow + kw", "i + k", or similar arithmetic
            if ((idx.find('+') != std::string::npos || idx.find('-') != std::string::npos) &&
                ((idx.find("oh") != std::string::npos || idx.find("ow") != std::string::npos ||
                  idx.find("i") != std::string::npos || idx.find("o") != std::string::npos) &&
                 (idx.find("kh") != std::string::npos || idx.find("kw") != std::string::npos ||
                  idx.find("k0") != std::string::npos || idx.find("k1") != std::string::npos ||
                  idx.find("k") != std::string::npos))) {
                hasSlidingWindow = true;
                break;
            }
        }
        if (hasSlidingWindow) break;
    }

    // Identify input/output arrays early to help 1x1 detection
    std::vector<std::string> localInputArrays;
    std::string localOutputArray;
    size_t bestWriteRank = 0;
    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) {
            // Prefer indexed writes (real tensor outputs) over scalar temporaries like ii0/ii1.
            if (!acc.indexExpressions.empty()) {
                if (acc.indexExpressions.size() >= bestWriteRank) {
                    bestWriteRank = acc.indexExpressions.size();
                    localOutputArray = acc.arrayName;
                }
            } else if (localOutputArray.empty()) {
                localOutputArray = acc.arrayName;
            }
        } else {
            if (!acc.indexExpressions.empty() && std::find(localInputArrays.begin(), localInputArrays.end(), acc.arrayName) == localInputArrays.end()) {
                localInputArrays.push_back(acc.arrayName);
            }
        }
    }

    // Determine output indexing rank (used to disambiguate Conv vs high-rank/batched MatMul).
    // IMPORTANT: Ignore scalar temporaries like `sum` (writes with no indices).
    size_t outputIndexRank = 0;
    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite && !acc.indexExpressions.empty()) {
            // Prefer the maximum rank among indexed writes within this loop nest.
            // In practice, this picks the true output array (e.g., output[b][oc][oh][ow]).
            outputIndexRank = std::max(outputIndexRank, acc.indexExpressions.size());
        }
    }

    // Check for 1x1 convolution pattern (5-6 loops, spatial loops, reduction over IC with 1x1 kernel)
    bool is1x1Conv = false;
    if (la.nest.size() >= 5) {
        // Simple heuristic: 5+ loops without guards is often a 1x1 conv or similar spatial op
        // Check if it has NO explicit kernel loops (would have kh/kw if true conv with kernel)
        bool hasExplicitKernelLoops2 = false;
        for (const auto& loop : la.nest) {
            std::string var = loop.var;
            if (var == "kh" || var == "kw" || var == "k0" || var == "k1") {
                hasExplicitKernelLoops2 = true;
                break;
            }
        }

        // 1x1 convs are typically NCHW and still have rank-4 input/weight/output accesses.
        // Tighten this detection to avoid misclassifying high-rank/batched MatMul (e.g., 7D tensors).
        if (la.guards.empty() && !hasExplicitKernelLoops2 && outputIndexRank == 4) {
            std::set<std::string> rank4ReadArrays;
            for (const auto& acc : la.memoryAccesses) {
                if (!acc.isWrite && acc.indexExpressions.size() == 4) {
                    rank4ReadArrays.insert(acc.arrayName);
                }
            }
            // Expect at least two distinct rank-4 read arrays: input + weights.
            if (rank4ReadArrays.size() >= 2) {
                // Distinguish 1x1 Conv from Batched MatMul
                // 1x1 Conv: Input[b][c][oh][ow] varies with oh, ow. Weights[m][c][0][0] do NOT vary with oh, ow.
                // MatMul: A[b][m][i][k] varies with i. B[b][m][k][j] varies with j.
                // WE CHECK: Does one of the rank-4 inputs NOT depend on the two innermost loops?

                // Identify the two innermost loops used in OUTPUT indexing
                // This ensures we check dependencies against the actual output dimensions (i, j or oh, ow)
                // rather than incidental loops like reduction (k) or batch.
                std::string inner1 = "";
                std::string inner2 = "";

                // Helper to check if var exists in expr as a distinct token (prevents 'i' matching 'i1')
                auto isVarPresent = [](const std::string& expr, const std::string& var) {
                    size_t pos = expr.find(var);
                    while (pos != std::string::npos) {
                        char before = (pos == 0) ? ' ' : expr[pos-1];
                        char after = (pos + var.length() >= expr.length()) ? ' ' : expr[pos + var.length()];

                        auto isIdChar = [](char c) { return isalnum(c) || c == '_'; };

                        if (!isIdChar(before) && !isIdChar(after)) return true;

                        pos = expr.find(var, pos + 1);
                    }
                    return false;
                };

                const LoopPatternAnalysis::MemoryAccess* outAcc = nullptr;
                for (const auto& acc : la.memoryAccesses) {
                    if (acc.isWrite && acc.indexExpressions.size() >= 2) {
                        outAcc = &acc;
                        break;
                    }
                }

                if (outAcc) {
                    // Extract loop variables from output indices backwards (innermost first)
                    // E.g. Y[b][c][h][w] -> finds w then h
                    std::vector<std::string> usedLoops;
                    for (int i = (int)outAcc->indexExpressions.size() - 1; i >= 0; --i) {
                        std::string expr = outAcc->indexExpressions[i];
                        for (const auto& loop : la.nest) {
                             if (isVarPresent(expr, loop.var)) {
                                 bool found = false;
                                 for(const auto& s : usedLoops) if(s == loop.var) found = true;
                                 if(!found) usedLoops.push_back(loop.var);
                             }
                        }
                    }
                    if (usedLoops.size() >= 2) {
                        inner2 = usedLoops[0]; // Innermost dimension (e.g. w or j)
                        inner1 = usedLoops[1]; // Next innermost (e.g. h or i)
                    }
                }

                // If we couldn't resolve output loops, fallback to old logic (last 2 loops in nest)
                if (inner1.empty() || inner2.empty()) {
                    size_t n = la.nest.size();
                    if (n >= 2) {
                        inner1 = la.nest[n-2].var;
                        inner2 = la.nest[n-1].var;
                    }
                }

                bool hasSplitDependency = false; // True if one input depends on L1 only, other on L2 only (MatMul)
                bool hasSpatialDependency = false; // True if one input depends on BOTH L1 and L2 (Conv)

                int depL1Only = 0;
                int depL2Only = 0;
                int depBoth = 0;

                for (const auto& acc : la.memoryAccesses) {
                    if (acc.isWrite) continue;
                    if (acc.indexExpressions.size() != 4) continue;

                    bool usesL1 = false;
                    bool usesL2 = false;
                    for (const auto& idx : acc.indexExpressions) {
                        if (DetectorUtils::isVarPresent(idx, inner1)) usesL1 = true;
                        if (DetectorUtils::isVarPresent(idx, inner2)) usesL2 = true;
                    }

                    if (usesL1 && !usesL2) depL1Only++;
                    if (!usesL1 && usesL2) depL2Only++;
                    if (usesL1 && usesL2) depBoth++;
                }

                if (depL1Only > 0 && depL2Only > 0) hasSplitDependency = true; // Classic MatMul signature
                if (depBoth > 0) hasSpatialDependency = true; // Classic Conv signature

                // If it looks like a MatMul (Split Dependency) AND NOT a Spatial Conv, reject generic 1x1 classification.
                if (hasSplitDependency && !hasSpatialDependency) {
                    is1x1Conv = false;
                } else {
                    is1x1Conv = true;
                }
            }
        }
    }

    bool hasGroupLoop = false;
    bool hasGroupParams = false;
    bool hasGroupedWeightIndex = false;
    bool hasGroupLoopPattern = false;

    for (const auto& loop : la.nest) {
        if (loop.var == "g") hasGroupLoop = true;
        if (loop.init.find("go") != std::string::npos || loop.init.find("gi") != std::string::npos ||
            loop.bound.find("go") != std::string::npos || loop.bound.find("gi") != std::string::npos) {
            hasGroupParams = true;
        }
        if (loop.init.find("g+") != std::string::npos || loop.init.find("*g") != std::string::npos || loop.init.find("g*") != std::string::npos ||
            loop.bound.find("g+") != std::string::npos || loop.bound.find("*g") != std::string::npos || loop.bound.find("g*") != std::string::npos ||
            loop.step.find("g+") != std::string::npos || loop.step.find("*g") != std::string::npos || loop.step.find("g*") != std::string::npos) {
            hasGroupLoopPattern = true;
        }
        for (const auto& stmt : loop.bodyStatements) {
            if (stmt.find("go") != std::string::npos || stmt.find("gi") != std::string::npos) {
                hasGroupParams = true;
                break;
            }
            if (stmt.find("g+") != std::string::npos || stmt.find("*g") != std::string::npos || stmt.find("g*") != std::string::npos) {
                hasGroupLoopPattern = true;
            }
        }
    }

    for (const auto& acc : la.memoryAccesses) {
        if (acc.isWrite) continue;
        for (const auto& idx : acc.indexExpressions) {
            if (idx.find("gi*g") != std::string::npos || idx.find("go*g") != std::string::npos ||
                idx.find("(gi*g)") != std::string::npos || idx.find("(go*g)") != std::string::npos ||
                idx.find("gi * g") != std::string::npos || idx.find("go * g") != std::string::npos ||
                idx.find("c-g") != std::string::npos || idx.find("c - g") != std::string::npos ||
                idx.find("-(g)") != std::string::npos || idx.find("- g") != std::string::npos) {
                hasGroupedWeightIndex = true;
                break;
            }
        }
        if (hasGroupedWeightIndex) break;
    }

    const bool isGroupedConv = hasGroupedWeightIndex || (hasGroupLoop && (hasGroupParams || hasGroupLoopPattern));

    // Convolution requires either explicit kernel loops, sliding-window indexing, or a validated 1x1 conv signature.
    if (hasExplicitKernelLoops || hasSlidingWindow || is1x1Conv) {
        op.type = isGroupedConv ? OperationType::GROUPED_CONV : OperationType::CONVOLUTION;
        op.outputArray = localOutputArray;
        op.inputArrays = localInputArrays;

        // Extract convolution parameters using centralized functions.
        //
        // Rather than blindly assuming nest[2]=oh and nest[3]=ow (which fails for
        // loop orderings like oc,oh,ow,ic,kh,kw where nest[2]="ow" and nest[3]="ic"),
        // identify the spatial output loops by finding which loop variables appear in
        // the output write access, then use the last two of those as oh and ow.
        {
            // Collect loop vars that appear in the output write index, in nest order.
            std::vector<std::string> outSpatialVars;
            for (const auto& nestLoop : la.nest) {
                for (const auto& acc : la.memoryAccesses) {
                    if (acc.arrayName != localOutputArray || !acc.isWrite) continue;
                    bool found = false;
                    for (const auto& idx : acc.indexExpressions) {
                        if (DetectorUtils::isVarPresent(idx, nestLoop.var)) { found = true; break; }
                    }
                    // Also consider the flat-pointer case (including constant terms)
                    if (!found) {
                        for (const auto& acc2 : la.memoryAccesses) {
                            if (acc2.arrayName != localOutputArray) continue;
                            bool inAny = false;
                            for (const auto& idx2 : acc2.indexExpressions)
                                if (DetectorUtils::isVarPresent(idx2, nestLoop.var)) { inAny = true; break; }
                            if (!found) found = inAny;
                        }
                    }
                    if (found) { outSpatialVars.push_back(nestLoop.var); break; }
                }
            }

            // The last two output-spatial loops are oh (height) and ow (width).
            // Fall back to fixed nest indices only when detection gives fewer than 2 vars.
            std::string ohVar, owVar;
            if (outSpatialVars.size() >= 2) {
                ohVar = outSpatialVars[outSpatialVars.size() - 2];
                owVar = outSpatialVars[outSpatialVars.size() - 1];
            } else if (la.nest.size() >= 4) {
                // Legacy fallback for simple 5-loop conv (b,oc,oh,ow,ic)
                ohVar = la.nest[2].var;
                owVar = la.nest[3].var;
            } else if (la.nest.size() >= 3) {
                ohVar = la.nest[1].var;
                owVar = la.nest[2].var;
            }

            if (!ohVar.empty()) DetectorUtils::extractStrideAndPad(la, ohVar, op.strideH, op.padH);
            if (!owVar.empty()) DetectorUtils::extractStrideAndPad(la, owVar, op.strideW, op.padW);
        }

        // Populate arrayStrides for input arrays
        // For convolution, inputs typically have stride patterns in their indexing
        for (const auto& inputArr : op.inputArrays) {
            std::vector<std::string> strides;
            // Analyze memory accesses for this array to detect strides
            for (const auto& acc : la.memoryAccesses) {
                if (acc.arrayName == inputArr && !acc.indexExpressions.empty()) {
                    // For each dimension, check if there's a stride pattern
                    for (size_t dim = 0; dim < acc.indexExpressions.size(); ++dim) {
                        const std::string& idx = acc.indexExpressions[dim];
                        std::string detectedStride = "1"; // default

                        // Look for multiplication patterns like "var * stride"
                        for (const auto& loop : la.nest) {
                            size_t multPos = idx.find(loop.var + " *");
                            if (multPos != std::string::npos) {
                                std::string afterMult = idx.substr(multPos + loop.var.length() + 2);
                                size_t endPos = afterMult.find_first_of(" +-");
                                if (endPos != std::string::npos) {
                                    detectedStride = afterMult.substr(0, endPos);
                                } else {
                                    detectedStride = afterMult;
                                }
                                // Clean up
                                detectedStride.erase(0, detectedStride.find_first_not_of(" "));
                                detectedStride.erase(detectedStride.find_last_not_of(" ") + 1);
                                break;
                            }
                        }

                        // Ensure we have enough elements in strides vector
                        while (strides.size() <= dim) {
                            strides.push_back("1");
                        }
                        strides[dim] = detectedStride;
                    }
                    break; // Use the first matching access
                }
            }
            if (!strides.empty()) {
                op.arrayStrides[inputArr] = strides;
            }
        }

        // Extract kernel size from weight array
        std::string weightArray;
        for (const auto& arr : op.inputArrays) {
            if (arr.find("weight") != std::string::npos || arr == "w") {
                weightArray = arr;
                break;
            }
        }
        DetectorUtils::extractKernelSize(la, weightArray, op.kernelH, op.kernelW);

        // Extract input dimensions from guards if available
        for (const auto& guard : la.guards) {
            // Pattern: ii0 < 640 or ii1 < 640 (Look for upper bounds)
            std::string iiVars[] = {"ii0", "ii1", "ih", "iw", "in0", "in1"};
            for (const auto& ivar : iiVars) {
                // Priority: Look for upper bound (<) which gives the dimension
                size_t pos_lt = guard.find(ivar + "<");
                size_t pos_lt_sp = guard.find(ivar + " < ");

                size_t pos = std::string::npos;
                int opLen = 0;

                if (pos_lt != std::string::npos && (pos_lt_sp == std::string::npos || pos_lt < pos_lt_sp)) {
                    pos = pos_lt; opLen = 1;
                } else if (pos_lt_sp != std::string::npos) {
                    pos = pos_lt_sp; opLen = 3;
                }

                if (pos != std::string::npos) {
                    std::string res = guard.substr(pos + ivar.length() + opLen);
                    size_t end = res.find_first_of(" )&|");
                    if (end != std::string::npos) res = res.substr(0, end);
                    // Trim spaces
                    size_t first = res.find_first_not_of(" ");
                    if (first != std::string::npos) {
                        res.erase(0, first);
                        size_t last = res.find_last_not_of(" ");
                        if (last != std::string::npos) res.erase(last + 1);
                    }
                    // Reject "0" if we found it (unlikely with <, but safe)
                    if (res != "0") {
                        if (ivar.find('0') != std::string::npos || ivar.find('h') != std::string::npos) op.inH = res;
                        else op.inW = res;
                    }
                }
            }
        }

        // Scan for Padding in body statements if not found in loop init (e.g. ii0 = o0*s - PAD)
        if (op.padH == "0" || op.padW == "0") {
            for (const auto& loop : la.nest) {
                for (const auto& stmt : loop.bodyStatements) {
                    if (stmt.find("=") != std::string::npos) {
                        // Check for ii0 = ... - PAD
                        if (stmt.find("ii0") != std::string::npos || stmt.find("ih") != std::string::npos) {
                             size_t minus = stmt.find("-");
                             if (minus != std::string::npos && stmt.find("=") < minus) {
                                 std::string p = stmt.substr(minus + 1);
                                 size_t semi = p.find(";");
                                 if (semi != std::string::npos) p = p.substr(0, semi);
                                 size_t first = p.find_first_not_of(" ");
                                 if (first != std::string::npos) {
                                     p.erase(0, first);
                                     size_t last = p.find_last_not_of(" ");
                                     if (last != std::string::npos) p.erase(last + 1);
                                 }
                                 if (!p.empty()) op.padH = p;
                             }
                        }
                        // Check for ii1 = ... - PAD
                        if (stmt.find("ii1") != std::string::npos || stmt.find("iw") != std::string::npos) {
                             size_t minus = stmt.find("-");
                             if (minus != std::string::npos && stmt.find("=") < minus) {
                                 std::string p = stmt.substr(minus + 1);
                                 size_t semi = p.find(";");
                                 if (semi != std::string::npos) p = p.substr(0, semi);
                                 size_t first = p.find_first_not_of(" ");
                                 if (first != std::string::npos) {
                                     p.erase(0, first);
                                     size_t last = p.find_last_not_of(" ");
                                     if (last != std::string::npos) p.erase(last + 1);
                                 }
                                 if (!p.empty()) op.padW = p;
                             }
                        }
                    }
                }
            }
        }

        return true;
    }

    return false;
}