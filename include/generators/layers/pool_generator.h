#ifndef POOL_GENERATOR_H
#define POOL_GENERATOR_H

#include "../core/vector_generator.h"
#include "../../core/pattern_detector.h"
#include <map>
#include <string>
#include <vector>
#include <sstream>
#include <cmath>
#include <algorithm>

class PoolGenerator : public VectorGenerator {
public:
    std::string generate(const OperationAnalysis &analysis,
                        const std::map<std::string, std::vector<std::string>> &arrayDims) override {
        std::stringstream ss;
        
        if (analysis.type == OperationType::MAXPOOL) {
            return generateMaxPool(analysis, arrayDims);
        }
        return "// Unsupported pooling operation\n";
    }

private:
    std::string generateMaxPool(const OperationAnalysis &analysis,
                               const std::map<std::string, std::vector<std::string>> &arrayDims) {
        std::stringstream ss;
        int d = 0;
        
        // Guard against missing arrays
        if (analysis.inputArrays.empty() || analysis.outputArray.empty()) {
            return "// Error: Pooling operation missing input/output arrays\n";
        }
        
        std::string input = analysis.inputArrays[0];
        std::string output = analysis.outputArray;
        
        auto itIn = arrayDims.find(input);
        auto itOut = arrayDims.find(output);
        
        bool isFlat = (itIn == arrayDims.end() || itIn->second.empty());
        
        // Default dimensions
        int N = 1, C = 4, H_IN = 8, W_IN = 8, H_OUT = 4, W_OUT = 4;
        if (!isFlat && itIn != arrayDims.end() && itIn->second.size() >= 4) {
            try {
                N = std::stoi(itIn->second[0]);
                C = std::stoi(itIn->second[1]);
                H_IN = std::stoi(itIn->second[2]);
                W_IN = std::stoi(itIn->second[3]);
            } catch(...) {}
        }
        if (!isFlat && itOut != arrayDims.end() && itOut->second.size() >= 4) {
            try {
                H_OUT = std::stoi(itOut->second[2]);
                W_OUT = std::stoi(itOut->second[3]);
            } catch(...) {}
        }
        
        // Detect pooling parameters dynamically
        int stride_h = 2; // default
        int stride_w = 2;
        int kernel_h = 2;
        int kernel_w = 2;
        int pad_h = 0;
        int pad_w = 0;
        try {
            if (!analysis.strideH.empty()) stride_h = std::stoi(analysis.strideH);
            if (!analysis.strideW.empty()) stride_w = std::stoi(analysis.strideW);
            if (!analysis.kernelH.empty()) kernel_h = std::stoi(analysis.kernelH);
            if (!analysis.kernelW.empty()) kernel_w = std::stoi(analysis.kernelW);
            if (!analysis.padH.empty()) pad_h = std::stoi(analysis.padH);
            if (!analysis.padW.empty()) pad_w = std::stoi(analysis.padW);
        } catch(...) {}
        if (!isFlat) {
            // For maxpool, always calculate stride from input/output dimensions
            // since the loop structure doesn't always encode the stride explicitly
            if (H_OUT > 0) stride_h = H_IN / H_OUT;
            if (W_OUT > 0) stride_w = W_IN / W_OUT;
            // Kernel size should remain 2x2 for maxpool, not be overridden by stride
        }
        
        if (isFlat) {
            // Flat pointer generation
            line(ss, d, "// Auto-generated RVV MaxPool (flat)");
            line(ss, d, "#pragma GCC diagnostic push");
            line(ss, d, "#pragma GCC diagnostic ignored \"-Wbuiltin-macro-redefined\"");
            line(ss, d, "{");
            d++;
            loop(ss, d, "n", "1");
            loop(ss, d, "c_idx", "c");
            // Pre-compute output dimensions to avoid shadowing the function parameters 'h' and 'w'.
            // Using the same names for loop vars and dimension params causes the bound in
            // `for (int h = 0; h < h / stride_h; h++)` to evaluate as 0 at first iteration.
            line(ss, d, "const int h_out = h / " + std::to_string(stride_h) + ";");
            line(ss, d, "const int w_out = w / " + std::to_string(stride_w) + ";");
            loop(ss, d, "oh", "h_out");  // 'oh' does NOT shadow the function parameter 'h'
            loop(ss, d, "ow", "w_out");  // 'ow' does NOT shadow the function parameter 'w'
            line(ss, d+4, "int ih_start = oh * " + std::to_string(stride_h) + " - " + std::to_string(pad_h) + ";");
            line(ss, d+4, "int iw_start = ow * " + std::to_string(stride_w) + " - " + std::to_string(pad_w) + ";");
            line(ss, d+4, "float max_val = -FLT_MAX;");
            loop(ss, d+4, "kh", std::to_string(kernel_h));
            loop(ss, d+4, "kw", std::to_string(kernel_w));
            line(ss, d+6, "int ih = ih_start + kh;");
            line(ss, d+6, "int iw = iw_start + kw;");
            line(ss, d+6, "if (ih >= 0 && ih < h && iw >= 0 && iw < w) {");
            // Prefer stride-aware element addressing when available (computed at generator-time)
            {
                std::string in_access_gen;
                auto inStrIt = analysis.arrayStrides.find(input);
                if (inStrIt != analysis.arrayStrides.end() && inStrIt->second.size() >= 4) {
                    const auto &s = inStrIt->second;
                    in_access_gen = "*(" + input + " + n * " + s[0] + " + c_idx * " + s[1] + " + ih * " + s[2] + " + iw * " + s[3] + ")";
                } else {
                    in_access_gen = "*(" + input + " + n * (c * h * w) + c_idx * (h * w) + ih * w + iw)";
                }
                line(ss, d+7, "float in_val = " + in_access_gen + ";");
                line(ss, d+7, "if (in_val > max_val) max_val = in_val;");
            }
            line(ss, d+6, "}");
            end(ss, d+4);
            end(ss, d+4);
            // Output index: n * (C * H_out * W_out) + c * (H_out * W_out) + oh * W_out + ow
            line(ss, d+4, "*(" + output + " + n * (c * h_out * w_out) + c_idx * (h_out * w_out) + oh * w_out + ow) = max_val;");
            end(ss, d);
            end(ss, d);
            end(ss, d);
            end(ss, d);
            line(ss, d, "}");
            line(ss, d, "#pragma GCC diagnostic pop");
        } else {
            // Multidimensional generation with correct RVV vectorization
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
            line(ss, de, "if (ow >= output_width) { tmp_out[lane] = -FLT_MAX; continue; }");
            line(ss, de, "int ih_start = (int)h * stride_h - pad_h;");
            line(ss, de, "int iw_start = (int)ow * stride_w - pad_w;");
            line(ss, de, m_type_info.c_type + " curmax = -FLT_MAX;");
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
        }
        
        return ss.str();
    }
};

#endif // POOL_GENERATOR_H