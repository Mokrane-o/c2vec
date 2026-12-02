#ifndef DEEP_CONV_GENERATOR_H
#define DEEP_CONV_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <sstream>
#include <string>
#include <vector>

class DeepConvGenerator : public VectorGenerator {
private:
    static std::string trim(const std::string &s) {
        size_t b = s.find_first_not_of(" \t\n\r");
        size_t e = s.find_last_not_of(" \t\n\r");
        if (b == std::string::npos || e == std::string::npos) return "";
        return s.substr(b, e - b + 1);
    }

    static bool isIdentifier(const std::string &s) {
        if (s.empty()) return false;
        if (!(std::isalpha(static_cast<unsigned char>(s[0])) || s[0] == '_')) return false;
        for (size_t i = 1; i < s.size(); ++i) {
            unsigned char ch = static_cast<unsigned char>(s[i]);
            if (!(std::isalnum(ch) || ch == '_')) return false;
        }
        return true;
    }

    static bool tryParseInt(const std::string &raw, int &outVal) {
        std::string s = trim(raw);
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
    }

    static bool isIdentifierChar(char c) {
        unsigned char ch = static_cast<unsigned char>(c);
        return std::isalnum(ch) || ch == '_';
    }

    static bool extractAssignedValue(const std::string &stmt, const std::string &name, std::string &value) {
        std::string s = stmt;
        if (!s.empty() && s.back() == ';') s.pop_back();

        size_t pos = s.find(name);
        while (pos != std::string::npos) {
            bool leftOk = (pos == 0) || !isIdentifierChar(s[pos - 1]);
            size_t endName = pos + name.size();
            bool rightOk = (endName >= s.size()) || !isIdentifierChar(s[endName]);
            if (leftOk && rightOk) {
                size_t eq = s.find('=', endName);
                if (eq != std::string::npos) {
                    value = trim(s.substr(eq + 1));
                    return !value.empty();
                }
            }
            pos = s.find(name, pos + 1);
        }
        return false;
    }

    static std::string extractIncrement(const std::string &stepExpr, const std::string &var) {
        std::string s = trim(stepExpr);
        if (s.empty() || var.empty()) return "";

        std::string needle1 = var + "+=";
        std::string needle2 = var + " +=";
        size_t pos = s.find(needle1);
        if (pos == std::string::npos) pos = s.find(needle2);
        if (pos != std::string::npos) {
            size_t plusEq = s.find("+=", pos);
            if (plusEq != std::string::npos) {
                size_t begin = plusEq + 2;
                size_t end = s.find(',', begin);
                std::string inc = (end == std::string::npos) ? s.substr(begin) : s.substr(begin, end - begin);
                inc = trim(inc);
                if (!inc.empty()) return inc;
            }
        }

        if (s.find(var + "++") != std::string::npos || s.find("++" + var) != std::string::npos) {
            return "1";
        }

        return "";
    }

    static bool hasAliasDeclaration(const LoopPatternAnalysis::LoopInfo &loop, const std::string &aliasVar) {
        if (aliasVar.empty()) return false;
        for (const auto &stmt : loop.bodyStatements) {
            std::string cleaned = trim(stmt);
            if (cleaned.find(aliasVar + " =") != std::string::npos || cleaned.find(aliasVar + "=") != std::string::npos) {
                return true;
            }
        }
        return false;
    }

    static const LoopPatternAnalysis::LoopInfo *findLoopByVar(const LoopPatternAnalysis &la, const std::string &var) {
        for (const auto &loop : la.nest) {
            if (loop.var == var) return &loop;
        }
        return nullptr;
    }

    static std::string defaultIfUnset(const std::string &value, const std::string &fallback) {
        std::string v = trim(value);
        if (v.empty() || v == "UNSET") return fallback;
        return v;
    }

public:
    std::string generate(const OperationAnalysis &analysis,
                         const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        const auto &la = analysis.loopAnalysis;
        if (la.nest.size() < 6) return "";

        std::string out = analysis.outputArray.empty() ? "y" : analysis.outputArray;
        std::string in, weight, bias;
        for (const auto &arr : analysis.inputArrays) {
            if ((arr.find("weight") != std::string::npos || arr == "w") && weight.empty()) {
                weight = arr;
            } else if (arr.find("bias") != std::string::npos && bias.empty()) {
                bias = arr;
            } else if (in.empty()) {
                in = arr;
            }
        }

        if (in.empty() && !analysis.inputArrays.empty()) in = analysis.inputArrays.front();
        if (weight.empty() && analysis.inputArrays.size() >= 2) weight = analysis.inputArrays[1];

        std::map<std::string, size_t> readRanks;
        std::map<std::string, size_t> writeRanks;
        for (const auto &acc : la.memoryAccesses) {
            if (acc.arrayName.empty()) continue;
            size_t rank = acc.indexExpressions.size();
            if (acc.isWrite) {
                auto it = writeRanks.find(acc.arrayName);
                if (it == writeRanks.end() || rank > it->second) writeRanks[acc.arrayName] = rank;
            } else {
                auto it = readRanks.find(acc.arrayName);
                if (it == readRanks.end() || rank > it->second) readRanks[acc.arrayName] = rank;
            }
        }

        auto pickBestByRank = [&](const std::map<std::string, size_t> &ranks,
                                  const std::string &excludeA,
                                  const std::string &excludeB,
                                  size_t minRank) {
            std::string bestName;
            size_t bestRank = 0;
            for (const auto &kv : ranks) {
                if (kv.first == excludeA || kv.first == excludeB) continue;
                if (kv.second < minRank) continue;
                auto itDims = arrayDims.find(kv.first);
                if (itDims == arrayDims.end()) continue;
                if (itDims->second.size() < minRank) continue;
                if (bestName.empty() || kv.second > bestRank) {
                    bestName = kv.first;
                    bestRank = kv.second;
                }
            }
            return bestName;
        };

        // Repair missing or misidentified arrays using observed access ranks.
        if (out.empty() || writeRanks.find(out) == writeRanks.end()) {
            std::string guessedOut = pickBestByRank(writeRanks, "", "", 4);
            if (!guessedOut.empty()) out = guessedOut;
        }
        if (in.empty() || readRanks.find(in) == readRanks.end()) {
            std::string guessedIn = pickBestByRank(readRanks, out, "", 4);
            if (!guessedIn.empty()) in = guessedIn;
        }
        if (weight.empty() || readRanks.find(weight) == readRanks.end() || weight == in) {
            std::string guessedW = pickBestByRank(readRanks, out, in, 4);
            if (!guessedW.empty()) weight = guessedW;
        }

        // Bias is optional; when not identified by matcher, infer rank-1 read.
        if (bias.empty()) {
            for (const auto &kv : readRanks) {
                if (kv.first == out || kv.first == in || kv.first == weight) continue;
                if (kv.second == 1) {
                    bias = kv.first;
                    break;
                }
            }
        }

        // Last-resort common ONNX2C parameter names.
        if (out.empty() && arrayDims.find("y") != arrayDims.end()) out = "y";
        if (in.empty() && arrayDims.find("x") != arrayDims.end()) in = "x";
        if (weight.empty() && arrayDims.find("w") != arrayDims.end()) weight = "w";
        if (bias.empty() && arrayDims.find("bias") != arrayDims.end()) bias = "bias";

        if (out.empty() || in.empty() || weight.empty()) return "";

        auto itOut = arrayDims.find(out);
        auto itIn = arrayDims.find(in);
        auto itW = arrayDims.find(weight);
        if (itOut == arrayDims.end() || itIn == arrayDims.end() || itW == arrayDims.end()) return "";
        if (itOut->second.size() < 4 || itIn->second.size() < 4 || itW->second.size() < 4) return "";

        std::string bVar = "b", gVar = "g", mVar = "m", cVar = "c", o0Var = "o0", o1Var = "o1";
        std::string wMExpr = mVar, wCExpr = "", wK0Expr = "k0", wK1Expr = "k1";

        for (const auto &acc : la.memoryAccesses) {
            if (acc.arrayName == out && acc.isWrite && acc.indexExpressions.size() >= 4) {
                if (isIdentifier(trim(acc.indexExpressions[0]))) bVar = trim(acc.indexExpressions[0]);
                if (isIdentifier(trim(acc.indexExpressions[1]))) mVar = trim(acc.indexExpressions[1]);
                if (isIdentifier(trim(acc.indexExpressions[2]))) o0Var = trim(acc.indexExpressions[2]);
                if (isIdentifier(trim(acc.indexExpressions[3]))) o1Var = trim(acc.indexExpressions[3]);
                break;
            }
        }

        for (const auto &acc : la.memoryAccesses) {
            if (acc.arrayName == in && !acc.isWrite && acc.indexExpressions.size() >= 4) {
                if (isIdentifier(trim(acc.indexExpressions[1]))) cVar = trim(acc.indexExpressions[1]);
                break;
            }
        }

        for (const auto &acc : la.memoryAccesses) {
            if (acc.arrayName == weight && !acc.isWrite && acc.indexExpressions.size() >= 4) {
                wMExpr = trim(acc.indexExpressions[0]);
                wCExpr = trim(acc.indexExpressions[1]);
                wK0Expr = trim(acc.indexExpressions[2]);
                wK1Expr = trim(acc.indexExpressions[3]);
                break;
            }
        }

        if (wMExpr.empty()) wMExpr = mVar;
        if (wCExpr.empty()) wCExpr = cVar + " - (gi * " + gVar + ")";
        if (wK0Expr.empty()) wK0Expr = "k0";
        if (wK1Expr.empty()) wK1Expr = "k1";

        const LoopPatternAnalysis::LoopInfo *gLoop = nullptr;
        const LoopPatternAnalysis::LoopInfo *mLoop = nullptr;
        const LoopPatternAnalysis::LoopInfo *cLoop = nullptr;

        for (const auto &loop : la.nest) {
            if (!gLoop && (loop.var == "g" || loop.var == gVar)) gLoop = &loop;
            if (!mLoop && (loop.var == mVar || loop.bound.find("go") != std::string::npos || loop.init.find("go") != std::string::npos)) {
                mLoop = &loop;
            }
            if (!cLoop && (loop.var == cVar || loop.bound.find("gi") != std::string::npos || loop.init.find("gi") != std::string::npos)) {
                cLoop = &loop;
            }
        }

        if (gLoop && isIdentifier(gLoop->var)) gVar = gLoop->var;

        std::string goExpr = "1";
        std::string giExpr = "1";
        for (const auto &loop : la.nest) {
            for (const auto &stmt : loop.bodyStatements) {
                std::string val;
                if (extractAssignedValue(stmt, "go", val)) goExpr = val;
                if (extractAssignedValue(stmt, "gi", val)) giExpr = val;
            }
        }

        std::string gBound = (gLoop && !trim(gLoop->bound).empty()) ? trim(gLoop->bound) : "1";
        std::string bBound = !itOut->second[0].empty() ? itOut->second[0] : "1";

        std::string mStart = (mLoop && !trim(mLoop->init).empty()) ? trim(mLoop->init) : (goExpr + " * " + gVar);
        std::string mEnd = (mLoop && !trim(mLoop->bound).empty()) ? trim(mLoop->bound) : (goExpr + " * (" + gVar + " + 1)");
        std::string cStart = (cLoop && !trim(cLoop->init).empty()) ? trim(cLoop->init) : (giExpr + " * " + gVar);
        std::string cEnd = (cLoop && !trim(cLoop->bound).empty()) ? trim(cLoop->bound) : (giExpr + " * (" + gVar + " + 1)");

        const LoopPatternAnalysis::LoopInfo *hLoop = nullptr;
        const LoopPatternAnalysis::LoopInfo *wLoop = nullptr;
        for (const auto &loop : la.nest) {
            if (!hLoop && (loop.var == o0Var || hasAliasDeclaration(loop, o0Var))) hLoop = &loop;
            if (!wLoop && (loop.var == o1Var || hasAliasDeclaration(loop, o1Var))) wLoop = &loop;
        }

        if ((!hLoop || !wLoop) && cLoop) {
            int cIdx = -1;
            for (int i = 0; i < static_cast<int>(la.nest.size()); ++i) {
                if (&la.nest[i] == cLoop) {
                    cIdx = i;
                    break;
                }
            }
            if (cIdx >= 2) {
                if (!hLoop) hLoop = &la.nest[cIdx - 2];
                if (!wLoop) wLoop = &la.nest[cIdx - 1];
            }
        }

        std::string outH = !itOut->second[2].empty() ? itOut->second[2] : "1";
        std::string outW = !itOut->second[3].empty() ? itOut->second[3] : "1";
        if (outH == "1" && hLoop && !trim(hLoop->bound).empty()) outH = trim(hLoop->bound);
        if (outW == "1" && wLoop && !trim(wLoop->bound).empty()) outW = trim(wLoop->bound);

        std::string inH = !itIn->second[2].empty() ? itIn->second[2] : defaultIfUnset(analysis.inH, "1");
        std::string inW = !itIn->second[3].empty() ? itIn->second[3] : defaultIfUnset(analysis.inW, "1");

        std::string kH = !itW->second[2].empty() ? itW->second[2] : defaultIfUnset(analysis.kernelH, "1");
        std::string kW = !itW->second[3].empty() ? itW->second[3] : defaultIfUnset(analysis.kernelW, "1");

        auto sanitizeAffineExpr = [&](const std::string &value, const std::string &fallback) {
            std::string v = trim(value);
            if (v.empty() || v == "UNSET") return fallback;
            if (v.find('[') != std::string::npos || v.find(']') != std::string::npos || v.find(';') != std::string::npos) {
                return fallback;
            }
            return v;
        };

        std::string strideH = sanitizeAffineExpr(analysis.strideH, "1");
        std::string strideW = sanitizeAffineExpr(analysis.strideW, "1");
        std::string padH = sanitizeAffineExpr(analysis.padH, "0");
        std::string padW = sanitizeAffineExpr(analysis.padW, "0");
        std::string dilH = sanitizeAffineExpr(analysis.dilationH, "1");
        std::string dilW = sanitizeAffineExpr(analysis.dilationW, "1");

        if (hLoop) {
            std::string inc = extractIncrement(hLoop->step, hLoop->var);
            if (!inc.empty()) strideH = inc;
            int initVal = 0;
            if (tryParseInt(hLoop->init, initVal) && initVal < 0) {
                padH = std::to_string(-initVal);
            }
        }
        if (wLoop) {
            std::string inc = extractIncrement(wLoop->step, wLoop->var);
            if (!inc.empty()) strideW = inc;
            int initVal = 0;
            if (tryParseInt(wLoop->init, initVal) && initVal < 0) {
                padW = std::to_string(-initVal);
            }
        }

        auto badExpr = [](const std::string &e) {
            return e.find('[') != std::string::npos ||
                   e.find(']') != std::string::npos ||
                   e.find(';') != std::string::npos;
        };
        if (badExpr(strideH)) strideH = "1";
        if (badExpr(strideW)) strideW = "1";
        if (badExpr(padH)) padH = "0";
        if (badExpr(padW)) padW = "0";
        if (badExpr(dilH)) dilH = "1";
        if (badExpr(dilW)) dilW = "1";

        if (badExpr(outH) || badExpr(outW) || badExpr(inH) || badExpr(inW)) {
            return "";
        }

        int goVal = 0, giVal = 0;
        bool useDepthwiseUnitPath = tryParseInt(goExpr, goVal) && tryParseInt(giExpr, giVal) && goVal == 1 && giVal == 1;

        const std::string mIndexExpr = useDepthwiseUnitPath ? gVar : mVar;
        const std::string cIndexExpr = useDepthwiseUnitPath ? gVar : cVar;
        const std::string weightExprGeneric = weight + "[" + wMExpr + "][" + wCExpr + "][" + wK0Expr + "][" + wK1Expr + "]";
        const std::string weightExprDepthwise = weight + "[" + gVar + "][0][k0][k1]";
        const std::string weightExprFinal = useDepthwiseUnitPath ? weightExprDepthwise : weightExprGeneric;

        const bool useStride2GatherFastPath =
#ifdef C2VEC_TARGET_SVE
            false; // RVV's doubled-LMUL table lookup has no SVE register-group equivalent.
#else
            (strideW == "2" && m_sew == "32" && m_type_info.op_suffix == "f" &&
             m_lmul.find("f") == std::string::npos && lmulToInt(m_lmul) <= 4);
#endif
        const std::string stride2GatherWideLmul =
            useStride2GatherFastPath ? intToLmul(lmulToInt(m_lmul) * 2) : "";

        applyLmulHeuristic(outW, true);

        std::stringstream ss;
        int de = 0;
        line(ss, de, "// Grouped/Depthwise convolution");
        loop(ss, de++, bVar, bBound);
        line(ss, de, "const uint32_t go = " + goExpr + ";");
        line(ss, de, "const uint32_t gi = " + giExpr + ";");
        loop(ss, de++, gVar, gBound);

        if (!useDepthwiseUnitPath) {
            line(ss, de++, "for (int32_t " + mVar + " = " + mStart + "; " + mVar + " < " + mEnd + "; ++" + mVar + ") {");
        }
        loop(ss, de++, o0Var, outH);
        line(ss, de, "int32_t __in_h_base = (int32_t)" + o0Var + " * " + strideH + " - " + padH + ";");
        smLoop(ss, de++, o1Var, outW);

        line(ss, de, vfloat_t() + " v_acc = " + generateVfmv_v_f(bias.empty() ? getZeroValue() : (bias + "[" + mIndexExpr + "]"), "vl") + ";");
        if (useStride2GatherFastPath && m_type_info.c_type == "float") {
            line(ss, de, "vuint16" + m_lmul + "_t v_even_idx = __riscv_vmul_vx_u16" + m_lmul + "(__riscv_vid_v_u16" + m_lmul + "(vl), 2, vl);");
        }
        if (!useDepthwiseUnitPath) {
            line(ss, de++, "for (int32_t " + cVar + " = " + cStart + "; " + cVar + " < " + cEnd + "; ++" + cVar + ") {");
        }
        loop(ss, de++, "k0", kH);
        line(ss, de, "int32_t ii0 = __in_h_base + (k0 * " + dilH + ");");
        line(ss, de, "if (ii0 < 0 || ii0 >= " + inH + ") continue;");
        line(ss, de, "const " + m_type_info.c_type + " *row_ptr = &" + in + "[" + bVar + "][" + cIndexExpr + "][ii0][0];");
        loop(ss, de++, "k1", kW);
        line(ss, de, "const " + m_type_info.c_type + " w_val = " + weightExprFinal + ";");
        line(ss, de, "int32_t iw_b = (int32_t)" + o1Var + " * " + strideW + " - " + padW + " + (k1 * " + dilW + ");");
        line(ss, de, "int32_t iw_e = iw_b + (int32_t)((vl - 1) * " + strideW + ");");
        if (useStride2GatherFastPath && m_type_info.c_type == "float") {
            line(ss, de, "int32_t iw_e_wide = iw_b + (int32_t)(vl * 2) - 1;");
        }
        line(ss, de, vfloat_t() + " v_in;");
        if (useStride2GatherFastPath && m_type_info.c_type == "float") {
            line(ss, de, "if (iw_b >= 0 && iw_e_wide < " + inW + ") {");
        } else {
            line(ss, de, "if (iw_b >= 0 && iw_e < " + inW + ") {");
        }
        if (strideW == "1") {
            line(ss, de + 1, "v_in = " + generateVle("row_ptr + iw_b", "vl") + ";");
        } else if (useStride2GatherFastPath && m_type_info.c_type == "float") {
            line(ss, de + 1, "vfloat32" + stride2GatherWideLmul + "_t v_in_wide = __riscv_vle32_v_f32" + stride2GatherWideLmul + "(row_ptr + iw_b, vl * 2);");
            line(ss, de + 1, "vfloat32" + stride2GatherWideLmul + "_t v_in_gathered = __riscv_vrgatherei16_vv_f32" + stride2GatherWideLmul + "(v_in_wide, v_even_idx, vl);");
            line(ss, de + 1, "v_in = __riscv_vget_v_f32" + stride2GatherWideLmul + "_f32" + m_lmul + "(v_in_gathered, 0);");
        } else {
            line(ss, de + 1, "v_in = " + generateVlse("row_ptr + iw_b", strideW + " * " + std::to_string(m_type_info.element_size), "vl") + ";");
        }
        line(ss, de, "} else {");
        line(ss, de + 1, m_type_info.c_type + " __rvv_pack_in[vl];");
        loop(ss, de + 1, "lane", "vl");
        line(ss, de + 2, "int32_t __idx = iw_b + (int32_t)lane * " + strideW + ";");
        line(ss, de + 2, "__rvv_pack_in[lane] = (__idx >= 0 && __idx < " + inW + ") ? row_ptr[__idx] : (" + m_type_info.c_type + ")0;");
        end(ss, de + 1);
        line(ss, de + 1, "v_in = " + generateVle("__rvv_pack_in", "vl") + ";");
        line(ss, de, "}");
        line(ss, de, "v_acc = " + generateVfmacc_vf("v_acc", "w_val", "v_in", "vl") + ";");
        end(ss, --de);
        end(ss, --de);
        if (!useDepthwiseUnitPath) {
            line(ss, --de, "}");
        }

        line(ss, de, generateVse("&" + out + "[" + bVar + "][" + mIndexExpr + "][" + o0Var + "][" + o1Var + "_rvv]", "v_acc", "vl") + ";");

        end(ss, --de);
        end(ss, --de);
        if (!useDepthwiseUnitPath) {
            line(ss, --de, "}");
        }
        end(ss, --de);
        end(ss, --de);

        return ss.str();
    }
};

#endif // DEEP_CONV_GENERATOR_H
