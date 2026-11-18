#ifndef TRANSPOSE_GENERATOR_H
#define TRANSPOSE_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include <map>
#include <string>
#include <vector>
#include <sstream>

class TransposeGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        if (analysis.inputArrays.empty() || analysis.outputArray.empty()) {
            return "// Error: Transpose operation missing input/output arrays\n";
        }

        const std::string input = analysis.inputArrays[0];
        const std::string output = analysis.outputArray;
        const auto &nest = analysis.loopAnalysis.nest;

        if (nest.empty()) {
            return "// Error: Transpose operation has no loop nest\n";
        }

        const auto *inAcc = findAccess(analysis, input, false);
        const auto *outAcc = findAccess(analysis, output, true);

        if (!inAcc || !outAcc || nest.size() < 1) {
            return generateScalarFallback(analysis);
        }

        const std::vector<std::string> inDims = getDims(arrayDims, input, inAcc->indexExpressions.size());
        const std::vector<std::string> outDims = getDims(arrayDims, output, outAcc->indexExpressions.size());
        const std::vector<std::string> inDimStrides = computeDimStrides(inDims);
        const std::vector<std::string> outDimStrides = computeDimStrides(outDims);

        const std::string innerVar = nest.back().var;
        const std::string innerBound = nest.back().bound;

        const std::string inBaseOffset = buildOffsetExpr(*inAcc, inDimStrides, innerVar, "0");
        const std::string outBaseOffset = buildOffsetExpr(*outAcc, outDimStrides, innerVar, "0");

        const std::string inStrideElems = buildInnerStrideExpr(*inAcc, inDimStrides, innerVar);
        const std::string outStrideElems = buildInnerStrideExpr(*outAcc, outDimStrides, innerVar);

        std::stringstream ss;
        ss << "// RVV-optimized transpose\n";

        int d = 1;
        for (size_t i = 0; i + 1 < nest.size(); ++i) {
            loop(ss, d++, nest[i].var, nest[i].bound);
        }
        smLoop(ss, d++, innerVar, innerBound);

        const std::string inFlat = getFlattenedPtr(input, arrayDims, true);
        const std::string outFlat = getFlattenedPtr(output, arrayDims, false);

        const std::string inBasePtr = "(" + inFlat + " + (" + inBaseOffset + "))";
        const std::string outBasePtr = "(" + outFlat + " + (" + outBaseOffset + "))";

        std::string inStart;
        if (isOne(inStrideElems)) {
            inStart = inBasePtr + " + " + innerVar;
            line(ss, d, vfloat_t() + " v_data = " + generateVle(inStart, "vl") + ";");
        } else {
            inStart = inBasePtr + " + (" + innerVar + " * (" + inStrideElems + "))";
            std::string inStrideBytes = "(" + inStrideElems + " * sizeof(" + m_type_info.c_type + "))";
            line(ss, d, vfloat_t() + " v_data = " + generateVlse(inStart, inStrideBytes, "vl") + ";");
        }

        std::string outStart;
        if (isOne(outStrideElems)) {
            outStart = outBasePtr + " + " + innerVar;
            line(ss, d, generateVse(outStart, "v_data", "vl") + ";");
        } else {
            outStart = outBasePtr + " + (" + innerVar + " * (" + outStrideElems + "))";
            std::string outStrideBytes = "(" + outStrideElems + " * sizeof(" + m_type_info.c_type + "))";
            line(ss, d, generateVsse(outStart, outStrideBytes, "v_data", "vl") + ";");
        }

        line(ss, d, innerVar + "_rvv += vl;");

        while (d > 1) end(ss, --d);
        return ss.str();
    }

private:
    const LoopPatternAnalysis::MemoryAccess *findAccess(const OperationAnalysis &analysis,
                                                        const std::string &arrayName,
                                                        bool isWrite) const {
        for (const auto &acc : analysis.loopAnalysis.memoryAccesses) {
            if (acc.arrayName == arrayName && acc.isWrite == isWrite) return &acc;
        }
        return nullptr;
    }

    std::vector<std::string> getDims(const std::map<std::string, std::vector<std::string>> &arrayDims,
                                     const std::string &name,
                                     size_t fallbackRank) const {
        auto it = arrayDims.find(name);
        if (it != arrayDims.end() && !it->second.empty()) return it->second;
        return std::vector<std::string>(fallbackRank, "1");
    }

    std::vector<std::string> computeDimStrides(const std::vector<std::string> &dims) const {
        if (dims.empty()) return {};
        std::vector<std::string> strides(dims.size(), "1");
        std::string running = "1";
        for (int i = static_cast<int>(dims.size()) - 1; i >= 0; --i) {
            strides[i] = running;
            running = "(" + running + ") * (" + dims[i] + ")";
        }
        return strides;
    }

    std::string buildCoeffExpr(const std::map<std::string, std::string> &coeffMap,
                               const std::string &innerVar,
                               const std::string &innerExpr) const {
        std::vector<std::string> terms;
        for (const auto &entry : coeffMap) {
            const std::string &var = entry.first;
            const std::string &coeff = entry.second;
            if (var.empty()) {
                terms.push_back("(" + coeff + ")");
            } else {
                const std::string varExpr = (var == innerVar) ? innerExpr : var;
                terms.push_back("(" + coeff + ") * (" + varExpr + ")");
            }
        }
        if (terms.empty()) return "0";
        std::string out = terms[0];
        for (size_t i = 1; i < terms.size(); ++i) out += " + " + terms[i];
        return out;
    }

    std::string buildOffsetExpr(const LoopPatternAnalysis::MemoryAccess &acc,
                                const std::vector<std::string> &dimStrides,
                                const std::string &innerVar,
                                const std::string &innerExpr) const {
        if (!acc.indexCoeffs.empty()) {
            std::vector<std::string> terms;
            for (size_t d = 0; d < acc.indexCoeffs.size() && d < dimStrides.size(); ++d) {
                const std::string dimExpr = buildCoeffExpr(acc.indexCoeffs[d], innerVar, innerExpr);
                if (dimExpr == "0") continue;
                terms.push_back("(" + dimExpr + ") * (" + dimStrides[d] + ")");
            }
            if (terms.empty()) return "0";
            std::string out = terms[0];
            for (size_t i = 1; i < terms.size(); ++i) out += " + " + terms[i];
            return out;
        }

        if (!acc.indexExpressions.empty()) {
            std::vector<std::string> terms;
            for (size_t d = 0; d < acc.indexExpressions.size() && d < dimStrides.size(); ++d) {
                std::string expr = acc.indexExpressions[d];
                replaceWholeWord(expr, innerVar, innerExpr);
                terms.push_back("(" + expr + ") * (" + dimStrides[d] + ")");
            }
            if (terms.empty()) return "0";
            std::string out = terms[0];
            for (size_t i = 1; i < terms.size(); ++i) out += " + " + terms[i];
            return out;
        }

        return "0";
    }

    std::string buildInnerStrideExpr(const LoopPatternAnalysis::MemoryAccess &acc,
                                     const std::vector<std::string> &dimStrides,
                                     const std::string &innerVar) const {
        if (!acc.indexCoeffs.empty()) {
            std::vector<std::string> terms;
            for (size_t d = 0; d < acc.indexCoeffs.size() && d < dimStrides.size(); ++d) {
                auto it = acc.indexCoeffs[d].find(innerVar);
                if (it == acc.indexCoeffs[d].end()) continue;
                terms.push_back("(" + it->second + ") * (" + dimStrides[d] + ")");
            }
            if (terms.empty()) return "0";
            std::string out = terms[0];
            for (size_t i = 1; i < terms.size(); ++i) out += " + " + terms[i];
            return out;
        }

        for (size_t d = 0; d < acc.indexExpressions.size() && d < dimStrides.size(); ++d) {
            if (hasIndexVar(acc.indexExpressions[d], innerVar)) {
                return dimStrides[d];
            }
        }

        return "0";
    }

    void replaceWholeWord(std::string &text, const std::string &from, const std::string &to) const {
        if (from.empty() || from == to) return;
        size_t pos = 0;
        while ((pos = text.find(from, pos)) != std::string::npos) {
            bool leftOk = (pos == 0) || (!std::isalnum(static_cast<unsigned char>(text[pos - 1])) && text[pos - 1] != '_');
            const size_t endPos = pos + from.size();
            bool rightOk = (endPos == text.size()) || (!std::isalnum(static_cast<unsigned char>(text[endPos])) && text[endPos] != '_');
            if (leftOk && rightOk) {
                text.replace(pos, from.size(), to);
                pos += to.size();
            } else {
                pos = endPos;
            }
        }
    }

    bool isOne(const std::string &expr) const {
        return expr == "1" || expr == "(1)";
    }

    std::string generateScalarFallback(const OperationAnalysis &analysis) {
        const auto &nest = analysis.loopAnalysis.nest;
        if (analysis.inputArrays.empty() || analysis.outputArray.empty() || nest.empty()) {
            return "// Error: cannot generate scalar fallback for transpose\n";
        }

        const std::string input = analysis.inputArrays[0];
        const std::string output = analysis.outputArray;
        const std::string inIdx = getAccessIdx(input, analysis);
        const std::string outIdx = getAccessIdx(output, analysis);

        std::stringstream ss;
        int d = 1;
        for (const auto &loopInfo : nest) {
            loop(ss, d++, loopInfo.var, loopInfo.bound);
        }
        line(ss, d, output + outIdx + " = " + input + inIdx + ";");
        while (d > 1) end(ss, --d);
        return ss.str();
    }
};

#endif // TRANSPOSE_GENERATOR_H
