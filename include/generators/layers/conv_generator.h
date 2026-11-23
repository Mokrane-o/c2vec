#ifndef CONV_GENERATOR_H
#define CONV_GENERATOR_H

#include "deep_conv_generator.h"
#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include "../../matchers/DetectorUtils.h"
#include <map>
#include <string>
#include <vector>
#include <sstream>
#include <algorithm>
#include <regex>
#include <cctype>
#include <limits>

class ConvGenerator : public VectorGenerator {
private:
    struct ConvSemanticRoles {
        int batchIdx = -1, outChannelIdx = -1, outHeightIdx = -1, outWidthIdx = -1;
        int inChannelIdx = -1, kernelHeightIdx = -1, kernelWidthIdx = -1;
    };

    ConvSemanticRoles detectLoopSemantics(const LoopPatternAnalysis &la, const std::string &outArray, const std::string &weightArray) {
        ConvSemanticRoles roles;
        auto findIdx = [&](const std::string &expr) {
            for (size_t i = 0; i < la.nest.size(); i++) {
                if (!la.nest[i].var.empty() && DetectorUtils::isVarPresent(expr, la.nest[i].var)) return (int)i;
            }
            return -1;
        };
        for (const auto& acc : la.memoryAccesses) {
            if (acc.arrayName == outArray && acc.isWrite && acc.indexExpressions.size() >= 4) {
                roles.batchIdx = findIdx(acc.indexExpressions[0]);
                roles.outChannelIdx = findIdx(acc.indexExpressions[1]);
                roles.outHeightIdx = findIdx(acc.indexExpressions[2]);
                roles.outWidthIdx = findIdx(acc.indexExpressions[3]);
                break;
            }
        }
        if (!weightArray.empty()) {
            for (const auto& acc : la.memoryAccesses) {
                if (acc.arrayName == weightArray && acc.indexExpressions.size() >= 4) {
                    roles.inChannelIdx = findIdx(acc.indexExpressions[1]);
                    roles.kernelHeightIdx = findIdx(acc.indexExpressions[2]);
                    roles.kernelWidthIdx = findIdx(acc.indexExpressions[3]);
                    break;
                }
            }
        }
        if (roles.inChannelIdx == -1) {
            for (int i = 0; i < (int)la.nest.size(); i++) {
                if (i != roles.batchIdx && i != roles.outChannelIdx && i != roles.outHeightIdx && i != roles.outWidthIdx) {
                    roles.inChannelIdx = i; break;
                }
            }
        }
        // Fallback for flat pointers: assume standard loop order if memory access detection failed
        if (roles.outChannelIdx == -1 && la.nest.size() >= 5) {
            roles.outChannelIdx = 0;
            roles.outHeightIdx = 1;
            roles.outWidthIdx = 2;
            if (la.nest.size() >= 6) roles.inChannelIdx = 3;
            if (la.nest.size() >= 6) {
                roles.kernelHeightIdx = la.nest.size() - 2;
                roles.kernelWidthIdx = la.nest.size() - 1;
            }
        }
        return roles;
    }

    struct SpatialIndex {
        int64_t stride, padding, dilation;

        bool operator==(const SpatialIndex&) const = default;
    };

    static std::optional<SpatialIndex> inferSpatialIndex(const LoopPatternAnalysis &analysis,
            const std::string &input, size_t dim, int outputLoop, int kernelLoop) {
        if (outputLoop < 0 || kernelLoop < 0 || outputLoop == kernelLoop) return std::nullopt;

        const auto &outputVar = analysis.nest[outputLoop].var;
        const auto &kernelVar = analysis.nest[kernelLoop].var;
        constexpr int64_t limit = std::numeric_limits<int32_t>::max();
        std::optional<SpatialIndex> result;
        for (const auto &access : analysis.memoryAccesses) {
            if (access.isWrite || access.arrayName != input) continue;
            if (access.affineIndices.size() != 4 || !access.affineIndices[dim]) return std::nullopt;
            const auto &index = *access.affineIndices[dim];
            const auto stride = index.coefficients.find(outputVar);
            const auto dilation = index.coefficients.find(kernelVar);
            if (index.coefficients.size() != 2 || stride == index.coefficients.end() ||
                dilation == index.coefficients.end() || stride->second <= 0 || stride->second > limit ||
                dilation->second <= 0 || dilation->second > limit || index.offset > 0 || index.offset < -limit) {
                return std::nullopt;
            }

            const SpatialIndex spatial{stride->second, -index.offset, dilation->second};
            if (result && *result != spatial) return std::nullopt;
            result = spatial;
        }
        return result;
    }

    void inferMacros(const std::string& bound, const std::string& val, std::string& macro, const std::string& prefix) {
        if (!std::all_of(bound.begin(), bound.end(), [](char c) { return isdigit(c) || c == '_'; }) && std::all_of(val.begin(), val.end(), ::isdigit)) {
            size_t lastDigitPos = bound.find_last_not_of("0123456789");
            if (lastDigitPos != std::string::npos) macro = prefix + bound.substr(lastDigitPos + 1);
        }
    }

public:
    std::string generate(const OperationAnalysis &analysis, const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        const auto& nest = analysis.loopAnalysis.nest;
        if (nest.size() < 5) return "";

        // Grouped/depthwise patterns emitted by onnx2c use explicit go/gi declarations
        // and grouped channel expressions (e.g. c-(gi*g)). Route those loops through
        // the dedicated grouped-convolution generator before canonical-conv guards.
        bool hasGroupDecls = false;
        bool hasGroupedWeightExpr = false;
        bool sawGroupLoopVar = false;
        bool hasGroupLoopPattern = false;
        for (const auto& loop : analysis.loopAnalysis.nest) {
            if (loop.var == "g") sawGroupLoopVar = true;
            if (loop.init.find("g+") != std::string::npos || loop.init.find("*g") != std::string::npos || loop.init.find("g*") != std::string::npos ||
                loop.bound.find("g+") != std::string::npos || loop.bound.find("*g") != std::string::npos || loop.bound.find("g*") != std::string::npos ||
                loop.step.find("g+") != std::string::npos || loop.step.find("*g") != std::string::npos || loop.step.find("g*") != std::string::npos) {
                hasGroupLoopPattern = true;
            }
            for (const auto& stmt : loop.bodyStatements) {
                if (stmt.find("go") != std::string::npos || stmt.find("gi") != std::string::npos) {
                    hasGroupDecls = true;
                    break;
                }
                if (stmt.find("g+") != std::string::npos || stmt.find("*g") != std::string::npos || stmt.find("g*") != std::string::npos) {
                    hasGroupLoopPattern = true;
                }
            }
            if (hasGroupDecls) break;
        }
        for (const auto& acc : analysis.loopAnalysis.memoryAccesses) {
            if (acc.isWrite) continue;
            for (const auto& idx : acc.indexExpressions) {
                if (idx.find("gi*g") != std::string::npos || idx.find("gi * g") != std::string::npos ||
                    idx.find("(gi*g)") != std::string::npos || idx.find("(gi * g)") != std::string::npos ||
                    idx.find("go*g") != std::string::npos || idx.find("go * g") != std::string::npos ||
                    idx.find("(go*g)") != std::string::npos || idx.find("(go * g)") != std::string::npos ||
                    idx.find("c-g") != std::string::npos || idx.find("c - g") != std::string::npos ||
                    idx.find("-(g)") != std::string::npos || idx.find("- g") != std::string::npos) {
                    hasGroupedWeightExpr = true;
                    break;
                }
            }
            if (hasGroupedWeightExpr) break;
        }
        if (hasGroupDecls || hasGroupedWeightExpr || (sawGroupLoopVar && hasGroupLoopPattern)) {
            DeepConvGenerator groupedConvGen;
            groupedConvGen.updateTypeInfo(analysis);
            return groupedConvGen.generate(analysis, arrayDims);
        }

        auto isSimpleLoopForm = [](const LoopPatternAnalysis::LoopInfo& L) -> bool {
            auto trim = [](std::string s) {
                size_t b = s.find_first_not_of(" \t\n\r");
                size_t e = s.find_last_not_of(" \t\n\r");
                if (b == std::string::npos || e == std::string::npos) return std::string();
                return s.substr(b, e - b + 1);
            };
            std::string init = trim(L.init);
            std::string step = trim(L.step);
            bool zeroInit = (init.empty() || init == "0");
            bool unitStep = (step.empty() || step == "1" || step == "+1" || step == "++" || step == "++" + L.var || step == L.var + "++" || step == "+=1");
            return zeroInit && unitStep;
        };

        auto containsLoopVarReference = [](const std::string& expr, const std::vector<LoopPatternAnalysis::LoopInfo>& loops) -> bool {
            for (const auto& L : loops) {
                if (L.var.empty()) continue;
                std::regex token("(^|[^A-Za-z0-9_])" + L.var + "([^A-Za-z0-9_]|$)");
                if (std::regex_search(expr, token)) return true;
            }
            return false;
        };

        auto isMalformedAffineExpr = [](const std::string& expr) -> bool {
            return expr.find('[') != std::string::npos ||
                   expr.find(']') != std::string::npos ||
                   expr.find(';') != std::string::npos;
        };

        std::stringstream ss;
        std::string out = analysis.outputArray.empty() ? "y" : analysis.outputArray, in, weight, bias;
        for (const auto& arr : analysis.inputArrays) {
            if (arr.find("weight") != std::string::npos || arr == "w") weight = arr;
            else if (arr.find("bias") != std::string::npos) bias = arr;
            else if (in.empty()) in = arr;
        }

        // Check if inputs are pointers (flat) or arrays (multi-dimensional)
        bool isPointerInput = in.empty() || arrayDims.find(in) == arrayDims.end() || arrayDims.at(in).empty();
        bool isPointerWeight = weight.empty() || arrayDims.find(weight) == arrayDims.end() || arrayDims.at(weight).empty();
        bool isPointerOutput = out.empty() || arrayDims.find(out) == arrayDims.end() || arrayDims.at(out).empty();
        ConvSemanticRoles r = detectLoopSemantics(analysis.loopAnalysis, out, weight);

        // Safety guard: only vectorize canonical conv loops (independent zero-based loops).
        // If loop bounds/init/step are dependent or non-canonical, fallback to original scalar code path.
        std::vector<int> roleIdx = {
            r.batchIdx, r.outChannelIdx, r.outHeightIdx, r.outWidthIdx,
            r.inChannelIdx, r.kernelHeightIdx, r.kernelWidthIdx
        };
        for (int idx : roleIdx) {
            if (idx < 0 || idx >= (int)nest.size()) continue;
            const auto& L = nest[idx];
            if (!isSimpleLoopForm(L)) return "";
            if (containsLoopVarReference(L.bound, nest)) return "";
        }

        auto getV = [&](int i, std::string d) { return (i >= 0 && i < (int)nest.size()) ? nest[i].var : d; };
        auto getB = [&](int i, std::string d) { return (i >= 0 && i < (int)nest.size()) ? (nest[i].bound.empty() ? d : nest[i].bound) : d; };
        std::string bV = getV(r.batchIdx, "b"), mV = getV(r.outChannelIdx, "m"), o0V = getV(r.outHeightIdx, "o0"), o1V = getV(r.outWidthIdx, "o1"), cV = getV(r.inChannelIdx, "c"), k0V = "kh", k1V = "kw";
        std::string bB = getB(r.batchIdx, "1"), mB = getB(r.outChannelIdx, "1"), o0B = getB(r.outHeightIdx, "1"), o1B = getB(r.outWidthIdx, "1"), cB = getB(r.inChannelIdx, "1"), k0B = getB(r.kernelHeightIdx, "1"), k1B = getB(r.kernelWidthIdx, "1");

        // Set dimension variables
        std::string inC = cB, outC = mB;
        std::string outH = o0B, outW = o1B;
        auto itOutDims = arrayDims.find(out);
        if (itOutDims != arrayDims.end() && itOutDims->second.size() >= 4) {
            outC = itOutDims->second[1];
            outH = itOutDims->second[2];
            outW = itOutDims->second[3];
        }
        std::string inH = analysis.inH, inW = analysis.inW;
        if (isPointerInput) {
            // Look for dimension parameters in scalars
            for (const auto& scalar : analysis.scalars) {
                if (scalar.find("in_c") != std::string::npos) inC = scalar;
                else if (scalar.find("out_c") != std::string::npos) outC = scalar;
                else if (scalar.find("h") != std::string::npos && inH.find("UNSET") != std::string::npos) inH = scalar;
                else if (scalar.find("w") != std::string::npos && inW.find("UNSET") != std::string::npos) inW = scalar;
            }
            // Fallback to common names
            if (inH.find("UNSET") != std::string::npos) inH = "h";
            if (inW.find("UNSET") != std::string::npos) inW = "w";
        }

        // Infer kernel dimensions from weight array first, then analysis
        auto itWeight = arrayDims.find(weight);
        bool weightFound = false;
        if (!weight.empty() && itWeight != arrayDims.end() && itWeight->second.size() >= 4) {
            k0B = itWeight->second[2]; // kernel height
            k1B = itWeight->second[3]; // kernel width
            weightFound = true;
        }
        
        // Infer input dimensions from input array
        auto itInput = arrayDims.find(in);
        if (!in.empty() && itInput != arrayDims.end() && itInput->second.size() >= 4) {
            inH = itInput->second[2];
            inW = itInput->second[3];
            inC = itInput->second[1];
        }
        
        if (!analysis.kernelH.empty() && analysis.kernelH != "UNSET" && k0B == "1" && !weightFound) {
            k0B = analysis.kernelH;
        }
        if (!analysis.kernelW.empty() && analysis.kernelW != "UNSET" && k1B == "1" && !weightFound) {
            k1B = analysis.kernelW;
        }

        std::string sY = analysis.strideH.empty() || analysis.strideH == "UNSET" ? "1" : analysis.strideH;
        std::string sX = analysis.strideW.empty() || analysis.strideW == "UNSET" ? "1" : analysis.strideW;
        
        // Override stride from scalars if available
        if (isPointerInput) {
            for (const auto& scalar : analysis.scalars) {
                if (scalar.find("stride") != std::string::npos) {
                    if (sY == "1") sY = scalar;
                    if (sX == "1") sX = scalar;
                }
            }
        }
        
        std::string pT = analysis.padH.empty() || analysis.padH == "UNSET" ? "0" : analysis.padH;
        std::string pL = analysis.padW.empty() || analysis.padW == "UNSET" ? "0" : analysis.padW;

        // ONNX2C represents asymmetric padding with a companion input
        // coordinate in the output-loop initializer, for example
        // `o0 = 0, i0 = 0` for top padding 0 and
        // `o0 = 0, i0 = -1` for top padding 1.  The operation metadata can
        // only carry one padding value per axis and may infer the trailing
        // padding instead.  Prefer the executable loop semantics when that
        // companion coordinate is available.
        auto inferLeadingPadFromLoop = [&](const std::string& outputLoopVar,
                                           std::string current,
                                           std::string& strideOut) {
            auto outputLoopIt = std::find_if(nest.begin(), nest.end(), [&](const auto& loop) {
                return loop.var == outputLoopVar;
            });
            if (outputLoopIt == nest.end()) {
                outputLoopIt = std::find_if(nest.begin(), nest.end(), [&](const auto& loop) {
                    return loop.step.find(outputLoopVar + "++") != std::string::npos;
                });
            }
            if (outputLoopIt == nest.end()) return current;
            const auto& outputLoop = *outputLoopIt;

            auto trim = [](std::string value) {
                const size_t first = value.find_first_not_of(" \t");
                const size_t last = value.find_last_not_of(" \t");
                return first == std::string::npos ? std::string() : value.substr(first, last - first + 1);
            };
            const std::string initValue = trim(outputLoop.init);
            const size_t directStridePos = outputLoop.step.find("+=");
            if (directStridePos != std::string::npos) {
                const size_t strideStart = directStridePos + 2;
                const size_t strideEnd = outputLoop.step.find(',', strideStart);
                const std::string detectedStride = trim(outputLoop.step.substr(
                    strideStart, strideEnd == std::string::npos
                        ? std::string::npos : strideEnd - strideStart));
                if (!detectedStride.empty()) strideOut = detectedStride;
            }
            // A zero-based output counter says nothing about input padding.
            // Only use this initializer when the analyzer selected the input alias.
            if (outputLoop.var != outputLoopVar) {
                if (initValue == "0") return initValue;
                if (initValue.size() > 1 && initValue[0] == '-' &&
                    std::all_of(initValue.begin() + 1, initValue.end(), [](unsigned char ch) {
                        return std::isdigit(ch);
                    })) {
                    return initValue.substr(1);
                }
            }
            if (outputLoop.init.find(',') == std::string::npos) return current;

            auto isInputAlias = [&](const std::string& alias) {
                const std::regex token("(^|[^A-Za-z0-9_])" + alias + "([^A-Za-z0-9_]|$)");
                for (const auto& access : analysis.loopAnalysis.memoryAccesses) {
                    if (access.arrayName != in) continue;
                    for (const auto& expression : access.indexExpressions) {
                        if (std::regex_search(expression, token)) return true;
                    }
                }
                return false;
            };

            size_t start = 0;
            while (start < outputLoop.init.size()) {
                const size_t comma = outputLoop.init.find(',', start);
                const std::string part = trim(outputLoop.init.substr(
                    start, comma == std::string::npos ? std::string::npos : comma - start));
                const size_t equals = part.find('=');
                if (equals != std::string::npos) {
                    const std::string alias = trim(part.substr(0, equals));
                    const std::string value = trim(part.substr(equals + 1));
                    if (alias != outputLoop.var &&
                        (isInputAlias(alias) || alias == "i0" || alias == "i1" ||
                         alias == "ih" || alias == "iw")) {
                        const std::string strideMarker = alias + "+=";
                        const size_t stridePos = outputLoop.step.find(strideMarker);
                        if (stridePos != std::string::npos) {
                            const size_t strideStart = stridePos + strideMarker.size();
                            const size_t strideEnd = outputLoop.step.find(',', strideStart);
                            const std::string detectedStride = trim(outputLoop.step.substr(
                                strideStart, strideEnd == std::string::npos
                                    ? std::string::npos : strideEnd - strideStart));
                            if (!detectedStride.empty()) strideOut = detectedStride;
                        }
                        if (value == "0") return std::string("0");
                        if (value.size() > 1 && value[0] == '-' &&
                            std::all_of(value.begin() + 1, value.end(), [](unsigned char ch) {
                                return std::isdigit(ch);
                            })) {
                            return value.substr(1);
                        }
                    }
                }
                if (comma == std::string::npos) break;
                start = comma + 1;
            }
            return current;
        };

        pT = inferLeadingPadFromLoop(o0V, pT, sY);
        pL = inferLeadingPadFromLoop(o1V, pL, sX);

        auto tryParseInt = [](const std::string& raw, int& outVal) -> bool {
            std::string s;
            s.reserve(raw.size());
            for (char ch : raw) {
                if (!std::isspace(static_cast<unsigned char>(ch))) s.push_back(ch);
            }
            if (s.empty()) return false;
            size_t start = (s[0] == '-' || s[0] == '+') ? 1 : 0;
            if (start >= s.size()) return false;
            for (size_t i = start; i < s.size(); ++i) {
                if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
            }
            try {
                outVal = std::stoi(s);
                return true;
            } catch (...) {
                return false;
            }
        };

        auto inferStridePadFromDims = [&](const std::string& inDimS,
                                          const std::string& outDimS,
                                          const std::string& kDimS,
                                          std::string& stride,
                                          std::string& pad) {
            if (!(stride == "1" && pad == "0")) return;
            int inDim = 0, outDim = 0, kDim = 0;
            if (!tryParseInt(inDimS, inDim) || !tryParseInt(outDimS, outDim) || !tryParseInt(kDimS, kDim)) return;
            if (inDim <= 0 || outDim <= 0 || kDim <= 0) return;

            bool found = false;
            int bestStride = 1;
            int bestPad = 0;
            for (int candStride = 1; candStride <= 8 && !found; ++candStride) {
                for (int candPad = 0; candPad <= kDim; ++candPad) {
                    int num = inDim + 2 * candPad - kDim;
                    if (num < 0) continue;
                    int calcOut = num / candStride + 1;
                    if (calcOut == outDim) {
                        bestStride = candStride;
                        bestPad = candPad;
                        found = true;
                        break;
                    }
                }
            }
            if (found) {
                stride = std::to_string(bestStride);
                pad = std::to_string(bestPad);
            }
        };

        std::string dY = analysis.dilationH.empty() || analysis.dilationH == "UNSET" ? "1" : analysis.dilationH;
        std::string dX = analysis.dilationW.empty() || analysis.dilationW == "UNSET" ? "1" : analysis.dilationW;

        // An input subscript determines the leading padding even when the output
        // shape also fits a different stride or trailing padding.
        const auto spatialH = inferSpatialIndex(analysis.loopAnalysis, in, 2, r.outHeightIdx, r.kernelHeightIdx);
        const auto spatialW = inferSpatialIndex(analysis.loopAnalysis, in, 3, r.outWidthIdx, r.kernelWidthIdx);
        if (spatialH) {
            sY = std::to_string(spatialH->stride);
            pT = std::to_string(spatialH->padding);
            dY = std::to_string(spatialH->dilation);
        }
        if (spatialW) {
            sX = std::to_string(spatialW->stride);
            pL = std::to_string(spatialW->padding);
            dX = std::to_string(spatialW->dilation);
        }

        auto buildOutputDimExpr = [&](const std::string& inDim,
                                      const std::string& kernelDim,
                                      const std::string& stride,
                                      const std::string& pad,
                                      const std::string& dilation) {
            return "((" + inDim + " + 2 * " + pad + " - (((" + kernelDim + " - 1) * " + dilation + ") + 1)) / " + stride + " + 1)";
        };

        const bool missingOutputShape = (itOutDims == arrayDims.end() || itOutDims->second.size() < 4);
        if (missingOutputShape && (isPointerOutput || outH == "1" || outW == "1")) {
            outH = buildOutputDimExpr(inH, k0B, sY, pT, dY);
            outW = buildOutputDimExpr(inW, k1B, sX, pL, dX);
        }

        if (!spatialH) inferStridePadFromDims(inH, outH, k0B, sY, pT);
        if (!spatialW) inferStridePadFromDims(inW, outW, k1B, sX, pL);

        const bool strideHeavyPath = (sX != "1" || sY != "1" || dX != "1" || dY != "1");
        applyLmulHeuristic(outW, strideHeavyPath);
        // For float32 stride-2 conv, LMUL=8 is typically memory-bound due to vlse.
        // Clamp to m4 to enable the contiguous-load + gather fast path below.
        if (sX == "2" && m_sew == "32" && m_type_info.op_suffix == "f" && lmulToInt(m_lmul) > 4) {
            m_lmul = "m4";
            m_type_info = TypeMapper::getTypeInfo(m_data_type, m_sew, m_lmul);
        }
        const bool preferPackFallback = false;

        // Guard against malformed affine expressions leaking from parser (e.g. "][k0][k1]").
        if (isMalformedAffineExpr(sY) || isMalformedAffineExpr(sX) ||
            isMalformedAffineExpr(pT) || isMalformedAffineExpr(pL) ||
            isMalformedAffineExpr(dY) || isMalformedAffineExpr(dX)) {
            return "";
        }

        std::string inHM = inH;
        std::string inWM = inW;
        
        // For pointer inputs, use the dimension parameters
        if (isPointerInput) {
            inHM = inH;
            inWM = inW;
        } else {
            // For array inputs, use macro names
            if (inHM.empty()) inHM = "IN_H";
            if (inWM.empty()) inWM = "IN_W";
        }
        
        // Fallback to constants if still empty
        if (inHM.empty()) inHM = "224"; 
        if (inWM.empty()) inWM = "224";

        auto generateWeightPack = [&](int d_lvl, bool tail, int u_size, const std::string& kH, const std::string& kW) {
            line(ss, d_lvl, m_type_info.c_type + " w_pack[(" + inC + ") * (" + kH + ") * (" + kW + ") * " + std::to_string(u_size) + "];");
            line(ss, d_lvl++, "for (int pc = 0; pc < " + inC + "; pc++) {");
            line(ss, d_lvl++, "for (int pkh = 0; pkh < " + kH + "; pkh++) {");
            line(ss, d_lvl++, "for (int pkw = 0; pkw < " + kW + "; pkw++) {");
            line(ss, d_lvl++, "for (int pu = 0; pu < " + std::to_string(u_size) + "; pu++) {");
            
            line(ss, d_lvl, "int p_idx = pc * (" + kH + " * " + kW + " * " + std::to_string(u_size) + ") + pkh * (" + kW + " * " + std::to_string(u_size) + ") + pkw * " + std::to_string(u_size) + " + pu;");
            if (tail) {
                line(ss, d_lvl, "if (pu < __m_step) {");
            }
            std::string mu = "(" + mV + " + pu)";
            std::string baseExpr = isPointerWeight ? ("*(" + weight + " + " + mu + " * (" + inC + " * " + k0B + " * " + k1B + ") + pc * (" + k0B + " * " + k1B + ") + pkh * " + k1B + " + pkw)") : (weight + "[" + mu + "][pc][pkh][pkw]");
            line(ss, d_lvl + (tail ? 1 : 0), "w_pack[p_idx] = " + (weight.empty() ? getZeroValue() : baseExpr) + ";");
            if (tail) {
                line(ss, d_lvl, "} else { w_pack[p_idx] = 0; }");
            }
            
            line(ss, --d_lvl, "}");
            line(ss, --d_lvl, "}");
            line(ss, --d_lvl, "}");
            line(ss, --d_lvl, "}");
        };

        bool is_pointwise_1x1 = (k0B == "1" && k1B == "1" && sY == "1" && sX == "1" && pT == "0" && pL == "0" && dY == "1" && dX == "1");

        if (is_pointwise_1x1) {
            int d = 0;
            line(ss, d, "// Pointwise 1x1 Convolution GEMM-style (flattened HW)");
            loop(ss, d++, bV, bB);

            std::string hwLimit = outH + " * " + outW;
            // Pick unroll to avoid vector register pressure.
            // Each accumulator consumes LMUL registers.
            // --conv-unroll-budget controls the target budget (default 16).
            // Setting --conv-unroll-budget=0 uses adaptive defaults (16 for non-stride-heavy, 8 otherwise).
            // For 1x1 we also reserve 1 overhead slot for v_in.
            const int lmul_int = std::max(1, lmulToInt(m_lmul));
            const int configuredUnrollBudget = CodegenConfig::convUnrollBudget();
            const int adaptiveUnrollBudget = strideHeavyPath ? 8 : 16;
            const int unrollBudget = (configuredUnrollBudget > 0) ? configuredUnrollBudget : adaptiveUnrollBudget;
            const int maxUnroll1x1 = std::max(1, 32 / lmul_int - 1);
            int unroll = std::max(1, std::min(unrollBudget / lmul_int, maxUnroll1x1));
            // Prefer a nearby divisor of output channels to avoid guarded tail paths.
            try {
                const int mb_val = std::stoi(mB);
                int bestUnroll = unroll;
                int bestDist = 1000000000;
                for (int cand = 1; cand <= maxUnroll1x1; ++cand) {
                    if (mb_val % cand != 0) continue;
                    const int dist = (cand > unroll) ? (cand - unroll) : (unroll - cand);
                    if (dist < bestDist || (dist == bestDist && cand > bestUnroll)) {
                        bestUnroll = cand;
                        bestDist = dist;
                    }
                }
                unroll = std::max(1, bestUnroll);
            } catch (...) {
            }
            
            

        auto emitMBlock1x1 = [&](int bodyIndent, bool guarded) {
                int inner = bodyIndent;
                std::string zeroExpr = generateVfmv_v_f(getZeroValue(), "vl");
                
                for (int u = 0; u < unroll; ++u) {
                    std::string mu = "(" + mV + " + " + std::to_string(u) + ")";
                    std::string initExpr = bias.empty() ? zeroExpr : generateVfmv_v_f(bias + "[" + mu + "]", "vl");
                    if (guarded) {
                        line(ss, inner, vfloat_t() + " v_sum_" + std::to_string(u) + " = " + zeroExpr + ";");
                        if (!bias.empty()) {
                            line(ss, inner, "if (" + std::to_string(u) + " < __m_step) {");
                            line(ss, inner + 1, "v_sum_" + std::to_string(u) + " = " + initExpr + ";");
                            line(ss, inner, "}");
                        }
                    } else {
                        line(ss, inner, vfloat_t() + " v_sum_" + std::to_string(u) + " = " + initExpr + ";");
                    }
                }

                loop(ss, inner++, cV, cB);
                
                std::string row_ptr_expr = isPointerInput ? (in + " + " + bV + " * (" + inC + " * " + inH + " * " + inW + ") + " + cV + " * (" + inH + " * " + inW + ")") : ("((" + m_type_info.c_type + "*)&" + in + "[" + bV + "][" + cV + "][0][0])");
                line(ss, inner, "const " + m_type_info.c_type + " *row_ptr = " + row_ptr_expr + ";");

                for (int u = 0; u < unroll; ++u) {
                    std::string mu = "(" + mV + " + " + std::to_string(u) + ")";
                    std::string weightExpr = "w_pack[" + cV + " * " + std::to_string(unroll) + " + " + std::to_string(u) + "]";
                    if (guarded) {
                        line(ss, inner, m_type_info.c_type + " w_val_" + std::to_string(u) + " = 0;");
                        line(ss, inner, "if (" + std::to_string(u) + " < __m_step) {");
                        line(ss, inner + 1, "w_val_" + std::to_string(u) + " = " + weightExpr + ";");
                        line(ss, inner, "}");
                    } else {
                        line(ss, inner, "const " + m_type_info.c_type + " w_val_" + std::to_string(u) + " = " + weightExpr + ";");
                    }
                }

                line(ss, inner, vfloat_t() + " v_in = " + generateVle("row_ptr + hw_rvv", "vl") + ";");

                for (int u = 0; u < unroll; ++u) {
                    if (guarded) {
                        line(ss, inner, "if (" + std::to_string(u) + " < __m_step) {");
                        line(ss, inner + 1, "v_sum_" + std::to_string(u) + " = " + generateVfmacc_vf("v_sum_" + std::to_string(u), "w_val_" + std::to_string(u), "v_in", "vl") + ";");
                        line(ss, inner, "}");
                    } else {
                        line(ss, inner, "v_sum_" + std::to_string(u) + " = " + generateVfmacc_vf("v_sum_" + std::to_string(u), "w_val_" + std::to_string(u), "v_in", "vl") + ";");
                    }
                }

                end(ss, --inner);

                for (int u = 0; u < unroll; ++u) {
                    std::string mu = "(" + mV + " + " + std::to_string(u) + ")";
                    std::string outputStore = isPointerOutput ?
                        (generateVse(out + " + " + bV + " * (" + outC + " * " + outH + " * " + outW + ") + " + mu + " * (" + outH + " * " + outW + ") + hw_rvv", "v_sum_" + std::to_string(u), "vl")) :
                        (generateVse("(((" + m_type_info.c_type + "*)&" + out + "[" + bV + "][" + mu + "][0][0]) + hw_rvv)", "v_sum_" + std::to_string(u), "vl"));
                    if (guarded) {
                        line(ss, inner, "if (" + std::to_string(u) + " < __m_step) {");
                        line(ss, inner + 1, outputStore + ";");
                        line(ss, inner, "}");
                    } else {
                        line(ss, inner, outputStore + ";");
                    }
                }
            };
            
            line(ss, d, "const uint32_t __m_full = (" + mB + " / " + std::to_string(unroll) + ") * " + std::to_string(unroll) + ";");
            loopSmStack.push_back("");
            line(ss, d++, "for (uint32_t " + mV + " = 0; " + mV + " < __m_full; " + mV + " += " + std::to_string(unroll) + ") {");
            smLoopRange(ss, d++, "hw", "0", hwLimit);
            generateWeightPack(d, false, unroll, "1", "1");
            emitMBlock1x1(d, false);
            end(ss, --d);
            end(ss, --d);
            
            bool statically_divisible = false;
            try {
                int mb_val = std::stoi(mB);
                if (mb_val % unroll == 0) statically_divisible = true;
            } catch (...) {}

            if (!statically_divisible) {
                line(ss, d, "if (__m_full < " + mB + ") {");
                line(ss, d + 1, "uint32_t " + mV + " = __m_full;");
                line(ss, d + 1, "int32_t __m_step = " + mB + " - __m_full;");
                smLoopRange(ss, d + 1, "hw", "0", hwLimit);
                generateWeightPack(d + 2, true, unroll, "1", "1");
                emitMBlock1x1(d + 2, true);
                end(ss, d + 1);
                line(ss, d, "}");
            }

            end(ss, --d);
            return ss.str();
        }

        // Use original loop bounds for output dimensions
        // outH = "((" + inHM + " + 2 * PAD_TOP - " + effKH + ") / STRIDE_H + 1)";
        // outW = "((" + inWM + " + 2 * PAD_LEFT - " + effKW + ") / STRIDE_W + 1)";

        int d = 0;
        line(ss, d, "// NO_INDENT");

        loop(ss, d++, bV, bB);

        line(ss, d, "int32_t top_bound = (" + pT + " + " + sY + " - 1) / " + sY + ";");
        line(ss, d, "int32_t bottom_bound = (" + inHM + " + " + pT + " - (" + k0B + " - 1) * " + dY + " + " + sY + " - 1) / " + sY + ";");
        line(ss, d, "top_bound = top_bound > " + outH + " ? " + outH + " : top_bound;");
        line(ss, d, "bottom_bound = bottom_bound > " + outH + " ? " + outH + " : bottom_bound;");
        line(ss, d, "bottom_bound = bottom_bound < top_bound ? top_bound : bottom_bound;");
        line(ss, d, "int32_t left_bound = (" + pL + " + " + sX + " - 1) / " + sX + ";");
        line(ss, d, "int32_t right_bound = (" + inWM + " + " + pL + " - (" + k1B + " - 1) * " + dX + " + " + sX + " - 1) / " + sX + ";");
        line(ss, d, "left_bound = left_bound > " + outW + " ? " + outW + " : left_bound;");
        line(ss, d, "right_bound = right_bound > " + outW + " ? " + outW + " : right_bound;");
        line(ss, d, "right_bound = right_bound < left_bound ? left_bound : right_bound;");

        // Pick unroll to avoid vector register pressure.
        // Border regions can need up to 3 overhead vectors (v_in, v_i_pre, v_o_pre),
        // so cap unroll to leave room: 32/lmul_int - 3 slots.
        // --conv-unroll-budget controls the target budget (default 16).
        // Setting --conv-unroll-budget=0 uses adaptive defaults (16 for non-stride-heavy, 8 otherwise).
        const int lmul_int = std::max(1, lmulToInt(m_lmul));
        const int configuredUnrollBudget = CodegenConfig::convUnrollBudget();
        const int adaptiveUnrollBudget = strideHeavyPath ? 8 : 16;
        const int unrollBudget = (configuredUnrollBudget > 0) ? configuredUnrollBudget : adaptiveUnrollBudget;
        const int maxUnrollGeneric = std::max(1, 32 / lmul_int - 3);
        int unroll = std::max(1, std::min(unrollBudget / lmul_int, maxUnrollGeneric));
        // Prefer a nearby divisor of output channels to avoid guarded tail paths.
        try {
            const int mb_val = std::stoi(mB);
            int bestUnroll = unroll;
            int bestDist = 1000000000;
            for (int cand = 1; cand <= maxUnrollGeneric; ++cand) {
                if (mb_val % cand != 0) continue;
                const int dist = (cand > unroll) ? (cand - unroll) : (unroll - cand);
                if (dist < bestDist || (dist == bestDist && cand > bestUnroll)) {
                    bestUnroll = cand;
                    bestDist = dist;
                }
            }
            unroll = std::max(1, bestUnroll);
        } catch (...) {
        }
        bool statically_divisible = false;
        try {
            int mb_val = std::stoi(mB);
            if (mb_val % unroll == 0) statically_divisible = true;
        } catch (...) {}

        auto emitO0Regions = [&](int currentD, bool guarded) {
            for (int region = 0; region < 3; ++region) {
                int d2 = currentD;
                if (region == 0) {
                    line(ss, d2++, "for (int32_t " + o0V + " = 0; " + o0V + " < top_bound; " + o0V + "++) {");
                } else if (region == 1) {
                    line(ss, d2++, "for (int32_t " + o0V + " = top_bound; " + o0V + " < bottom_bound; " + o0V + "++) {");
                } else {
                    line(ss, d2++, "for (int32_t " + o0V + " = bottom_bound; " + o0V + " < " + outH + "; " + o0V + "++) {");
                }

                line(ss, d2, "int32_t in_h_o = (int32_t)" + o0V + " * " + sY + " - " + pT + ";");

                auto emitWidthRegion = [&](const std::string& startExpr,
                                           const std::string& limitExpr,
                                           bool safeWidthRegion) {
                    int wd = d2;
                    smLoopRange(ss, wd++, o1V, startExpr, limitExpr);

                    // Strided input lanes must be loaded with the exact byte
                    // stride.  The gather shortcut is not equivalent for all
                    // RVV implementations and can select incorrect lanes.
                    const bool useStride2GatherFastPath = false;
                    const std::string stride2GatherWideLmul =
                        useStride2GatherFastPath ? intToLmul(lmulToInt(m_lmul) * 2) : "";
                    if (useStride2GatherFastPath) {
                        line(ss, wd, "vuint16" + m_lmul + "_t v_even_idx = __riscv_vmul_vx_u16" + m_lmul + "(__riscv_vid_v_u16" + m_lmul + "(vl), 2, vl);");
                    }

                    if (!preferPackFallback && !safeWidthRegion) {
                        line(ss, wd, vuint_t() + " v_i_pre = " + generateVid_v("vl") + ";");
                        line(ss, wd, "(void)v_i_pre;");
                        if (sX == "1") {
                            line(ss, wd, vint_t() + " v_o_pre = __riscv_vreinterpret_v_" + getUintTypeSuffix() + "_" + getIntTypeSuffix() + "(v_i_pre);");
                        } else {
                            line(ss, wd, vint_t() + " v_o_pre = " + generateVmul_vx("__riscv_vreinterpret_v_" + getUintTypeSuffix() + "_" + getIntTypeSuffix() + "(v_i_pre)", sX, "vl") + ";");
                        }
                        line(ss, wd, "(void)v_o_pre;");
                    }

                    auto emitMBlock = [&](int bodyIndent) {
                        int inner = bodyIndent;
                        std::string zeroExpr = generateVfmv_v_f(getZeroValue(), "vl");

                        for (int u = 0; u < unroll; ++u) {
                            std::string mu = "(" + mV + " + " + std::to_string(u) + ")";
                            std::string initExpr = bias.empty() ? zeroExpr : generateVfmv_v_f(bias + "[" + mu + "]", "vl");
                            if (guarded) {
                                line(ss, inner, vfloat_t() + " v_sum_" + std::to_string(u) + " = " + zeroExpr + ";");
                                if (!bias.empty()) {
                                    line(ss, inner, "if (" + std::to_string(u) + " < __m_step) {");
                                    line(ss, inner + 1, "v_sum_" + std::to_string(u) + " = " + initExpr + ";");
                                    line(ss, inner, "}");
                                }
                            } else {
                                line(ss, inner, vfloat_t() + " v_sum_" + std::to_string(u) + " = " + initExpr + ";");
                            }
                        }

                        bool is_3x3_s1_d1 = (k0B == "3" && k1B == "3" && sY == "1" && sX == "1" && dY == "1" && dX == "1");

                        if (CodegenConfig::convFast3x3S1() && is_3x3_s1_d1 && region == 1 && safeWidthRegion) {
                            loop(ss, inner++, cV, cB);
                            std::string b_ptr0 = isPointerInput ? (in + " + " + bV + " * (" + inC + " * " + inH + " * " + inW + ") + " + cV + " * (" + inH + " * " + inW + ") + (in_h_o) * " + inW) : ("&" + in + "[" + bV + "][" + cV + "][in_h_o][0]");
                            std::string b_ptr1 = isPointerInput ? (in + " + " + bV + " * (" + inC + " * " + inH + " * " + inW + ") + " + cV + " * (" + inH + " * " + inW + ") + (in_h_o + 1) * " + inW) : ("&" + in + "[" + bV + "][" + cV + "][in_h_o + 1][0]");
                            std::string b_ptr2 = isPointerInput ? (in + " + " + bV + " * (" + inC + " * " + inH + " * " + inW + ") + " + cV + " * (" + inH + " * " + inW + ") + (in_h_o + 2) * " + inW) : ("&" + in + "[" + bV + "][" + cV + "][in_h_o + 2][0]");
                            
                            line(ss, inner, "const " + m_type_info.c_type + " *row_ptr0 = " + b_ptr0 + ";");
                            line(ss, inner, "const " + m_type_info.c_type + " *row_ptr1 = " + b_ptr1 + ";");
                            line(ss, inner, "const " + m_type_info.c_type + " *row_ptr2 = " + b_ptr2 + ";");
                            line(ss, inner, "int32_t iw_b = (int32_t)" + o1V + " - " + pL + ";");

                            for (int kh = 0; kh < 3; ++kh) {
                                for (int kw = 0; kw < 3; ++kw) {
                                    line(ss, inner, "{");
                                    
                                    for (int u = 0; u < unroll; ++u) {
                                        std::string mu = "(" + mV + " + " + std::to_string(u) + ")";
                                        std::string weightExpr = "w_pack[" + cV + " * (9 * " + std::to_string(unroll) + ") + " + std::to_string(kh) + " * (3 * " + std::to_string(unroll) + ") + " + std::to_string(kw) + " * " + std::to_string(unroll) + " + " + std::to_string(u) + "]";
                                        if (guarded) {
                                            line(ss, inner + 1, m_type_info.c_type + " w_val_" + std::to_string(u) + " = 0;");
                                            line(ss, inner + 1, "if (" + std::to_string(u) + " < __m_step) {");
                                            line(ss, inner + 2, "w_val_" + std::to_string(u) + " = " + weightExpr + ";");
                                            line(ss, inner + 1, "}");
                                        } else {
                                            line(ss, inner + 1, "const " + m_type_info.c_type + " w_val_" + std::to_string(u) + " = " + weightExpr + ";");
                                        }
                                    }

                                    line(ss, inner + 1, vfloat_t() + " v_in = " + generateVle("row_ptr" + std::to_string(kh) + " + iw_b + " + std::to_string(kw), "vl") + ";");

                                    for (int u = 0; u < unroll; ++u) {
                                        if (guarded) {
                                            line(ss, inner + 1, "if (" + std::to_string(u) + " < __m_step) {");
                                            line(ss, inner + 2, "v_sum_" + std::to_string(u) + " = " + generateVfmacc_vf("v_sum_" + std::to_string(u), "w_val_" + std::to_string(u), "v_in", "vl") + ";");
                                            line(ss, inner + 1, "}");
                                        } else {
                                            line(ss, inner + 1, "v_sum_" + std::to_string(u) + " = " + generateVfmacc_vf("v_sum_" + std::to_string(u), "w_val_" + std::to_string(u), "v_in", "vl") + ";");
                                        }
                                    }
                                    line(ss, inner, "}");
                                }
                            }
                            end(ss, --inner);
                        } else {
                            loop(ss, inner++, cV, cB);
                            loop(ss, inner++, "kh", k0B);
                            
                            line(ss, inner, "int32_t ih = in_h_o + (kh * " + dY + ");");
                            line(ss, inner, "if (ih < 0 || ih >= " + inHM + ") continue;");
                            
                            std::string row_ptr_expr = isPointerInput ? (in + " + " + bV + " * (" + inC + " * " + inH + " * " + inW + ") + " + cV + " * (" + inH + " * " + inW + ") + ih * " + inW) : ("&" + in + "[" + bV + "][" + cV + "][ih][0]");
                            line(ss, inner, "const " + m_type_info.c_type + " *row_ptr = " + row_ptr_expr + ";");
                            const std::string row_ptr_intrinsic_expr = (m_type_info.op_suffix == "f" && m_sew == "16")
                                ? "C2RVV_CONST_F16_PTR(row_ptr + iw_b)"
                                : "row_ptr + iw_b";

                            loop(ss, inner++, "kw", k1B);

                            for (int u = 0; u < unroll; ++u) {
                                std::string mu = "(" + mV + " + " + std::to_string(u) + ")";
                                std::string weightExpr = "w_pack[" + cV + " * (" + k0B + " * " + k1B + " * " + std::to_string(unroll) + ") + kh * (" + k1B + " * " + std::to_string(unroll) + ") + kw * " + std::to_string(unroll) + " + " + std::to_string(u) + "]";
                                if (guarded) {
                                    line(ss, inner, m_type_info.c_type + " w_val_" + std::to_string(u) + " = 0;");
                                    line(ss, inner, "if (" + std::to_string(u) + " < __m_step) {");
                                    line(ss, inner + 1, "w_val_" + std::to_string(u) + " = " + weightExpr + ";");
                                    line(ss, inner, "}");
                                } else {
                                    line(ss, inner, "const " + m_type_info.c_type + " w_val_" + std::to_string(u) + " = " + weightExpr + ";");
                                }
                            }

                            line(ss, inner, "int32_t iw_b = (int32_t)" + o1V + " * " + sX + " - " + pL + " + (kw * " + dX + ");");
                            line(ss, inner, vfloat_t() + " v_in;");

                            if (preferPackFallback) {
                                line(ss, inner, m_type_info.c_type + " __rvv_pack_in[vl];");
                                line(ss, inner, "for (size_t __lane = 0; __lane < (size_t)vl; ++__lane) {");
                                line(ss, inner + 1, "int32_t __idx = iw_b + (int32_t)__lane * (" + sX + ");");
                                line(ss, inner + 1, "__rvv_pack_in[__lane] = (__idx >= 0 && __idx < " + inWM + ") ? row_ptr[__idx] : (" + m_type_info.c_type + ")0;");
                                line(ss, inner, "}");
                                line(ss, inner, "v_in = " + generateVle("__rvv_pack_in", "vl") + ";");
                            } else if (safeWidthRegion) {
                                if (sX == "1") {
                                    line(ss, inner, "v_in = " + generateVle("row_ptr + iw_b", "vl") + ";");
                                } else if (useStride2GatherFastPath && m_type_info.c_type == "float") {
                                    line(ss, inner, "vfloat32" + stride2GatherWideLmul + "_t v_in_wide = __riscv_vle32_v_f32" + stride2GatherWideLmul + "(row_ptr + iw_b, vl * 2);");
                                    line(ss, inner, "vfloat32" + stride2GatherWideLmul + "_t v_in_gathered = __riscv_vrgatherei16_vv_f32" + stride2GatherWideLmul + "(v_in_wide, v_even_idx, vl);");
                                    line(ss, inner, "v_in = __riscv_vget_v_f32" + stride2GatherWideLmul + "_f32" + m_lmul + "(v_in_gathered, 0);");
                                } else {
                                    line(ss, inner, "v_in = " + generateVlse("row_ptr + iw_b", sX + " * " + std::to_string(m_type_info.element_size), "vl") + ";");
                                }
                            } else {
                                int iw_e_indent = inner;
                                line(ss, inner, "int32_t iw_e = iw_b + (int32_t)((vl - 1) * " + sX + ");");
                                line(ss, inner, "if (iw_b >= 0 && iw_e < " + inWM + ") {");
                                if (sX == "1") {
                                    line(ss, inner + 1, "v_in = " + generateVle("row_ptr + iw_b", "vl") + ";");
                                } else if (useStride2GatherFastPath && m_type_info.c_type == "float") {
                                    line(ss, inner + 1, "vfloat32" + stride2GatherWideLmul + "_t v_in_wide = __riscv_vle32_v_f32" + stride2GatherWideLmul + "(row_ptr + iw_b, vl * 2);");
                                    line(ss, inner + 1, "vfloat32" + stride2GatherWideLmul + "_t v_in_gathered = __riscv_vrgatherei16_vv_f32" + stride2GatherWideLmul + "(v_in_wide, v_even_idx, vl);");
                                    line(ss, inner + 1, "v_in = __riscv_vget_v_f32" + stride2GatherWideLmul + "_f32" + m_lmul + "(v_in_gathered, 0);");
                                } else {
                                    line(ss, inner + 1, "v_in = " + generateVlse("row_ptr + iw_b", sX + " * " + std::to_string(m_type_info.element_size), "vl") + ";");
                                }
                                line(ss, inner, "} else {");
                                iw_e_indent = inner + 1;
                                
                                line(ss, iw_e_indent, vfloat_t() + " v_z = " + zeroExpr + ";");
                                line(ss, iw_e_indent, "if (iw_e < 0 || iw_b >= " + inWM + ") v_in = v_z;");
                                line(ss, iw_e_indent, "else {");
                                line(ss, iw_e_indent + 1, vint_t() + " v_c = " + generateVadd_vx("v_o_pre", "iw_b", "vl") + ";");
                                line(ss, iw_e_indent + 1, getMaskType() + " v_m = __riscv_vmand_mm_" + getMaskSuffix() + "(__riscv_vmsge_vx_" + getIntTypeSuffix() + "_" + getMaskSuffix() + "(v_c, 0, vl), __riscv_vmslt_vx_" + getIntTypeSuffix() + "_" + getMaskSuffix() + "(v_c, " + inWM + ", vl), vl);");
                                if (sX == "1") {
                                    line(ss, iw_e_indent + 1, "v_in = " + m_type_info.load_intrinsic + "_v_" + getTypeSuffix() + "_m(v_m, " + row_ptr_intrinsic_expr + ", vl);");
                                } else {
                                    line(ss, iw_e_indent + 1, "v_in = __riscv_vlse" + m_sew + "_v_" + getTypeSuffix() + "_m(v_m, " + row_ptr_intrinsic_expr + ", " + sX + " * " + std::to_string(m_type_info.element_size) + ", vl);");
                                }
                                line(ss, iw_e_indent, "}");
                                line(ss, inner, "}");
                            }

                            for (int u = 0; u < unroll; ++u) {
                                if (guarded) {
                                    line(ss, inner, "if (" + std::to_string(u) + " < __m_step) {");
                                    line(ss, inner + 1, "v_sum_" + std::to_string(u) + " = " + generateVfmacc_vf("v_sum_" + std::to_string(u), "w_val_" + std::to_string(u), "v_in", "vl") + ";");
                                    line(ss, inner, "}");
                                } else {
                                    line(ss, inner, "v_sum_" + std::to_string(u) + " = " + generateVfmacc_vf("v_sum_" + std::to_string(u), "w_val_" + std::to_string(u), "v_in", "vl") + ";");
                                }
                            }

                            for (int i = 0; i < 3; ++i) end(ss, --inner);
                        }

                        for (int u = 0; u < unroll; ++u) {
                            std::string mu = "(" + mV + " + " + std::to_string(u) + ")";
                            std::string outputStore = isPointerOutput ?
                                (generateVse(out + " + " + bV + " * (" + outC + " * " + outH + " * " + outW + ") + " + mu + " * (" + outH + " * " + outW + ") + " + o0V + " * " + outW + " + " + o1V, "v_sum_" + std::to_string(u), "vl")) :
                                (generateVse("&" + out + "[" + bV + "][" + mu + "][" + o0V + "][" + o1V + "]", "v_sum_" + std::to_string(u), "vl"));
                            if (guarded) {
                                line(ss, inner, "if (" + std::to_string(u) + " < __m_step) {");
                                line(ss, inner + 1, outputStore + ";");
                                line(ss, inner, "}");
                            } else {
                                line(ss, inner, outputStore + ";");
                            }
                        }
                    };

                    emitMBlock(wd);

                    end(ss, --wd);
                };

                emitWidthRegion("0", "(uint32_t)left_bound", false);
                emitWidthRegion("(uint32_t)left_bound", "(uint32_t)right_bound", true);
                emitWidthRegion("(uint32_t)right_bound", outW, false);
                
                end(ss, --d2);
            }
        };

        line(ss, d, "const uint32_t __m_full = (" + mB + " / " + std::to_string(unroll) + ") * " + std::to_string(unroll) + ";");
        loopSmStack.push_back("");
        line(ss, d++, "for (uint32_t " + mV + " = 0; " + mV + " < __m_full; " + mV + " += " + std::to_string(unroll) + ") {");
        generateWeightPack(d, false, unroll, k0B, k1B);
        emitO0Regions(d, false);
        end(ss, --d);

        if (!statically_divisible) {
            line(ss, d, "if (__m_full < " + mB + ") {");
            line(ss, d + 1, "uint32_t " + mV + " = __m_full;");
            line(ss, d + 1, "int32_t __m_step = " + mB + " - __m_full;");
            generateWeightPack(d + 1, true, unroll, k0B, k1B);
            emitO0Regions(d + 1, true);
            line(ss, d, "}");
        }

        end(ss, --d);

        return ss.str();
    }
};

#endif
