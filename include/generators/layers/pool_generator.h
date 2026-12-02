#ifndef POOL_GENERATOR_H
#define POOL_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include <map>
#include <string>
#include <vector>
#include <sstream>
#include <limits>
#include <stdexcept>

class PoolGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        std::stringstream ss;
        
        if (analysis.type == OperationType::MAXPOOL) {
            return generateMaxPool(analysis, arrayDims);
        }
        return "";
    }

private:
    std::string generateMaxPool(const OperationAnalysis &analysis,
                               const std::map<std::string, std::vector<std::string>> &arrayDims) {
        std::stringstream ss;
        if (analysis.inputArrays.empty() || analysis.outputArray.empty()) {
            return "";
        }
        
        std::string input = analysis.inputArrays[0];
        std::string output = analysis.outputArray;
        auto itIn = arrayDims.find(input);
        auto itOut = arrayDims.find(output);
        if (itIn == arrayDims.end() || itIn->second.size() != 4 ||
            itOut == arrayDims.end() || itOut->second.size() != 4) return "";

        auto parsePositive = [](const std::string& text, int& value) {
            try {
                size_t consumed = 0;
                long long parsed = std::stoll(text, &consumed);
                if (consumed != text.size() || parsed <= 0 ||
                    parsed > std::numeric_limits<int>::max()) return false;
                value = static_cast<int>(parsed);
                return true;
            } catch (const std::invalid_argument&) {
                return false;
            } catch (const std::out_of_range&) {
                return false;
            }
        };
        auto parseNonnegative = [](const std::string& text, int& value) {
            try {
                size_t consumed = 0;
                long long parsed = std::stoll(text, &consumed);
                if (consumed != text.size() || parsed < 0 ||
                    parsed > std::numeric_limits<int>::max()) return false;
                value = static_cast<int>(parsed);
                return true;
            } catch (const std::invalid_argument&) {
                return false;
            } catch (const std::out_of_range&) {
                return false;
            }
        };

        int N, C, H_IN, W_IN, N_OUT, C_OUT, H_OUT, W_OUT;
        if (!parsePositive(itIn->second[0], N) || !parsePositive(itIn->second[1], C) ||
            !parsePositive(itIn->second[2], H_IN) || !parsePositive(itIn->second[3], W_IN) ||
            !parsePositive(itOut->second[0], N_OUT) || !parsePositive(itOut->second[1], C_OUT) ||
            !parsePositive(itOut->second[2], H_OUT) || !parsePositive(itOut->second[3], W_OUT) ||
            N != N_OUT || C != C_OUT) return "";

        int stride_h, stride_w, kernel_h, kernel_w, pad_h, pad_w;
        if (!parsePositive(analysis.strideH, stride_h) || !parsePositive(analysis.strideW, stride_w) ||
            !parsePositive(analysis.kernelH, kernel_h) || !parsePositive(analysis.kernelW, kernel_w) ||
            !parseNonnegative(analysis.padH, pad_h) || !parseNonnegative(analysis.padW, pad_w)) return "";

        int d = 0;
        line(ss, d, "// Auto-generated RVV MaxPool");
        line(ss, d, "#pragma GCC diagnostic push");
        line(ss, d, "#pragma GCC diagnostic ignored \"-Wbuiltin-macro-redefined\"");
        line(ss, d, "{");
        d++;
        line(ss, d, "const int input_height = " + std::to_string(H_IN) + ";");
        line(ss, d, "const int input_width = " + std::to_string(W_IN) + ";");
        line(ss, d, "const int output_width = " + std::to_string(W_OUT) + ";");
        line(ss, d, "const int stride_h = " + std::to_string(stride_h) + ";");
        line(ss, d, "const int stride_w = " + std::to_string(stride_w) + ";");
        line(ss, d, "const int pad_h = " + std::to_string(pad_h) + ";");
        line(ss, d, "const int pad_w = " + std::to_string(pad_w) + ";");
        line(ss, d, "const int kernel_h = " + std::to_string(kernel_h) + ";");
        line(ss, d, "const int kernel_w = " + std::to_string(kernel_w) + ";");

        int de = d;
        loop(ss, de++, "n", std::to_string(N));
        loop(ss, de++, "c", std::to_string(C));
        loop(ss, de++, "h", std::to_string(H_OUT));
        smLoop(ss, de++, "w", std::to_string(W_OUT));

        line(ss, de, m_type_info.c_type + " tmp_out[vl];");
        loop(ss, de++, "lane", "vl");
        line(ss, de, "uint32_t ow = w_rvv + lane;");
        line(ss, de, "if (ow >= output_width) { tmp_out[lane] = " + getNegativeInfinity() + "; continue; }");
        line(ss, de, "int ih_start = (int)h * stride_h - pad_h;");
        line(ss, de, "int iw_start = (int)ow * stride_w - pad_w;");
        line(ss, de, m_type_info.c_type + " curmax = " + getNegativeInfinity() + ";");
        loop(ss, de++, "kh", "kernel_h");
        line(ss, de, "int ih = ih_start + (int)kh;");
        line(ss, de, "if (ih < 0 || ih >= input_height) continue;");
        loop(ss, de++, "kw", "kernel_w");
        line(ss, de, "int iw = iw_start + (int)kw;");
        line(ss, de, "if (iw < 0 || iw >= input_width) continue;");
        line(ss, de, m_type_info.c_type + " in_val = " + input + "[n][c][ih][iw];");
        line(ss, de, "if (curmax < in_val) curmax = in_val;");
        end(ss, --de);
        end(ss, --de);
        line(ss, de, "tmp_out[lane] = curmax;");
        end(ss, --de);

        line(ss, de, vfloat_t() + " v_out = " + generateVle("tmp_out", "vl") + ";");
        line(ss, de, generateVse("&" + output + "[n][c][h][w_rvv]", "v_out", "vl") + ";");

        end(ss, --de);
        end(ss, --de);
        end(ss, --de);
        end(ss, --de);
        line(ss, d, "}");
        line(ss, d, "#pragma GCC diagnostic pop");
        
        return ss.str();
    }
};

#endif // POOL_GENERATOR_H