#ifndef CODEGEN_CONFIG_H
#define CODEGEN_CONFIG_H

#include <string>

enum class SigmoidMode {
    FastApprox = 0,
    Skip = 1
};

enum class DataType {
    FLOAT32,
    FLOAT64,
    INT8,
    INT16,
    INT32,
    UINT8,
    UINT16,
    UINT32
};

struct CodegenConfig {
    // Data type configuration
    static DataType dataType() { return dataTypeRef(); }
    static void setDataType(DataType type) { dataTypeRef() = type; }
    static std::string getDataTypeString();

    // Vector configuration
    static std::string sew() { return sewRef(); }
    static void setSew(const std::string& s) { sewRef() = s; }

    static std::string lmul() { return lmulRef(); }
    static void setLmul(const std::string& l) { lmulRef() = l; }
    static int getLMUL() {
        std::string l = lmul();
        if (l == "m1") return 1;
        if (l == "m2") return 2;
        if (l == "m4") return 4;
        if (l == "m8") return 8;
        return 1; // default
    }

    // Hyperparameters
    static int resizeScale() { return resizeScaleRef(); }
    static void setResizeScale(int scale) { resizeScaleRef() = scale; }

    static size_t softmaxAxis() { return softmaxAxisRef(); }
    static void setSoftmaxAxis(size_t axis) { softmaxAxisRef() = axis; }

    static int convStrideH() { return convStrideHRef(); }
    static void setConvStrideH(int stride) { convStrideHRef() = stride; }

    static int convStrideW() { return convStrideWRef(); }
    static void setConvStrideW(int stride) { convStrideWRef() = stride; }

    static int convPadH() { return convPadHRef(); }
    static void setConvPadH(int pad) { convPadHRef() = pad; }

    static int convPadW() { return convPadWRef(); }
    static void setConvPadW(int pad) { convPadWRef() = pad; }

    // Activation clamping bounds
    static float activationClampMin() { return activationClampMinRef(); }
    static void setActivationClampMin(float min) { activationClampMinRef() = min; }

    static float activationClampMax() { return activationClampMaxRef(); }
    static void setActivationClampMax(float max) { activationClampMaxRef() = max; }

    // Sigmoid mode
    static SigmoidMode sigmoidMode() { return sigmoidModeRef(); }
    static void setSigmoidMode(SigmoidMode mode) { sigmoidModeRef() = mode; }

    // Operation filters
    static bool convEnabled() { return convEnabledRef(); }
    static void setConvEnabled(bool enabled) { convEnabledRef() = enabled; }

    // Convolution tuning
    static bool convFast3x3S1() { return convFast3x3S1Ref(); }
    static void setConvFast3x3S1(bool enabled) { convFast3x3S1Ref() = enabled; }

    static int convUnrollBudget() { return convUnrollBudgetRef(); }
    static void setConvUnrollBudget(int budget) { convUnrollBudgetRef() = budget; }

    static bool matmulEnabled() { return matmulEnabledRef(); }
    static void setMatmulEnabled(bool enabled) { matmulEnabledRef() = enabled; }

    static bool elementwiseEnabled() { return elementwiseEnabledRef(); }
    static void setElementwiseEnabled(bool enabled) { elementwiseEnabledRef() = enabled; }

    static bool maxpoolEnabled() { return maxpoolEnabledRef(); }
    static void setMaxpoolEnabled(bool enabled) { maxpoolEnabledRef() = enabled; }

    static bool reluEnabled() { return reluEnabledRef(); }
    static void setReluEnabled(bool enabled) { reluEnabledRef() = enabled; }

    static bool sigmoidEnabled() { return sigmoidEnabledRef(); }
    static void setSigmoidEnabled(bool enabled) { sigmoidEnabledRef() = enabled; }

    static bool siluEnabled() { return siluEnabledRef(); }
    static void setSiluEnabled(bool enabled) { siluEnabledRef() = enabled; }

    static bool reshapeEnabled() { return reshapeEnabledRef(); }
    static void setReshapeEnabled(bool enabled) { reshapeEnabledRef() = enabled; }

    static bool resizeEnabled() { return resizeEnabledRef(); }
    static void setResizeEnabled(bool enabled) { resizeEnabledRef() = enabled; }

    static bool sliceEnabled() { return sliceEnabledRef(); }
    static void setSliceEnabled(bool enabled) { sliceEnabledRef() = enabled; }

    static bool transposeEnabled() { return transposeEnabledRef(); }
    static void setTransposeEnabled(bool enabled) { transposeEnabledRef() = enabled; }

    static bool softmaxEnabled() { return softmaxEnabledRef(); }
    static void setSoftmaxEnabled(bool enabled) { softmaxEnabledRef() = enabled; }

    static bool concatEnabled() { return concatEnabledRef(); }
    static void setConcatEnabled(bool enabled) { concatEnabledRef() = enabled; }

    static bool splitEnabled() { return splitEnabledRef(); }
    static void setSplitEnabled(bool enabled) { splitEnabledRef() = enabled; }

private:
    static DataType& dataTypeRef() {
        static DataType type = DataType::FLOAT32;
        return type;
    }

    static std::string& sewRef() {
        static std::string s = 
#ifdef RVV_SEW
            std::to_string(RVV_SEW)
#else
            "32"
#endif
            ;
        return s;
    }

    static std::string& lmulRef() {
        static std::string l = 
#ifdef RVV_LMUL
            "m" + std::to_string(RVV_LMUL)
#else
            "m1"
#endif
            ;
        return l;
    }

    static int& resizeScaleRef() {
        static int scale = 2;
        return scale;
    }

    static size_t& softmaxAxisRef() {
        static size_t axis = 1;
        return axis;
    }

    static int& convStrideHRef() {
        static int stride = 1;
        return stride;
    }

    static int& convStrideWRef() {
        static int stride = 1;
        return stride;
    }

    static int& convPadHRef() {
        static int pad = 0;
        return pad;
    }

    static int& convPadWRef() {
        static int pad = 0;
        return pad;
    }

    static float& activationClampMinRef() {
        static float min = -10.0f;
        return min;
    }

    static float& activationClampMaxRef() {
        static float max = 10.0f;
        return max;
    }

    static SigmoidMode& sigmoidModeRef() {
        static SigmoidMode mode = SigmoidMode::FastApprox;
        return mode;
    }

    static bool& convEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& convFast3x3S1Ref() {
        // Enable specialized 3x3 s=1 fast path by default.
        static bool enabled = true;
        return enabled;
    }

    static int& convUnrollBudgetRef() {
        // Register-budget target used by conv unroll selection.
        // Higher values increase unroll (up to register-file limits).
        // 0 selects adaptive defaults in ConvGenerator.
        static int budget = 16;
        return budget;
    }

    static bool& matmulEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& elementwiseEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& maxpoolEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& reluEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& sigmoidEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& siluEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& reshapeEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& resizeEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& sliceEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& transposeEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& softmaxEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& concatEnabledRef() {
        static bool enabled = true;
        return enabled;
    }

    static bool& splitEnabledRef() {
        static bool enabled = true;
        return enabled;
    }
};

#endif // CODEGEN_CONFIG_H
