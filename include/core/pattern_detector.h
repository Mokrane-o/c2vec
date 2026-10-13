#ifndef PATTERN_DETECTOR_H
#define PATTERN_DETECTOR_H

#include "utils/ast_analyzer.h"
#include "core/OperationMatcher.h"
#include <string>
#include <vector>
#include <memory>

// Updated to match your main.cc logic and supported ops
enum class OperationType {
    GROUPED_CONV,      // Grouped/Depthwise Convolution
    MATMUL,            // Standard: Y += A * B
    GEMM,              // General: Y = alpha * A * B + beta * C
    ELEMENTWISE_OP,    // General Elementwise: Y = A op B (op: +, -, *)
    CONVOLUTION,       // Sliding window convolution
    MAXPOOL,           // Max pooling operation
    RESHAPE,           // Data movement without computation
    RESIZE,            // Spatial resizing (upsample/downsample)
    SLICE,             // Array slicing operations
    TRANSPOSE,         // Axis permutation (e.g., NCHW <-> NHWC)
    RELU,              // ReLU activation: max(0, x)
    SIGMOID,           // Sigmoid activation: 1 / (1 + exp(-x))
    SILU,              // SiLU activation: x * sigmoid(x)
    UNKNOWN
};

struct OperationAnalysis {
    OperationType type;
    std::string outputArray;
    std::vector<std::string> inputArrays;
    
    // Data types for arrays
    std::map<std::string, std::string> arrayDataTypes;
    
    // Scaling support for GEMM or Scaled Add
    std::string alphaVar = "1.0f"; 
    std::string betaVar = "0.0f";
    
    // Elementwise specific metadata
    std::string elementWiseOp; // Store "+", "*", "-", "relu", "sigmoid", or "silu"
    bool isScalarOp = false;   // True if it's Array op Scalar (e.g., A * 2.0f)
    std::string scalarVar;     // Stores the name of the scalar (e.g., "tensor_alpha")
    std::string scalarAccessType; // "*" for deref, "[0]" for index, "" for none
    std::string unaryMathFunc;  // Scalar unary math function name (sin, cos, tan, sinh, cosh, tanh)
    bool isReLU = false;       // True if pattern matches ReLU: X > 0 ? X : 0
    bool isSigmoid = false;    // True if pattern matches Sigmoid: 1 / (1 + exp(-X))
    bool isSiLU = false;       // True if pattern matches SiLU: X * sigmoid(X)
    bool isSoftmax = false;    // True if pattern matches Softmax: exp(x-max) / sum(exp(x-max))

    // Linear operation specific metadata (GEMM/MatMul)
    std::string linearOp;      // Store "gemm" or "matmul"
    bool isGEMM = false;       // True if pattern matches GEMM: C += A * B
    bool isMatMul = false;     // True if pattern matches MatMul

    // Convolution specific metadata
    std::string strideH = "1", strideW = "1";
    std::string padH = "0", padW = "0";
    std::string dilationH = "1", dilationW = "1";
    std::string inH, inW;
    std::string kernelH, kernelW;
    
    // New: Map array names to their respective strides in each dimension
    // e.g., inputArrays[0] -> {"1", "stride_w"}
    std::map<std::string, std::vector<std::string>> arrayStrides;
    
    // Data layout detection (NCHW vs NHWC vs other)
    std::string dataLayout = "NCHW"; // Default assumption
    
    // Resize specific metadata
    std::string resizeScale = "2";
    
    // Softmax specific metadata
    std::string softmaxAxis = "1";
    
    // Activation clamping bounds
    std::string activationClampMin = "-10.0f";
    std::string activationClampMax = "10.0f";
    
    // Explicit array roles for robust codegen
    std::string convInput, convWeight, convBias;
    std::string matmulA, matmulB, matmulC;

    // Function-level variable declarations (not just loop variables)
    std::vector<std::string> functionDeclarations;

    // Original source text of the loop being transformed (for scalar fallback)
    std::string originalLoopSource;

    // Scalar parameters from function
    std::vector<std::string> scalars;

    // Function name
    std::string functionName;

    LoopPatternAnalysis loopAnalysis;
};

class PatternDetector {
public:
    PatternDetector();
    
    /**
     * @brief Analyzes the math inside the loop to classify the operation.
     * @param loopAnalysis The structural info (iterators, arrays) from the analyzer.
     * @param scalarParams List of available scalar variables in the function scope.
     * @return OperationAnalysis containing the classification and metadata.
     */
    OperationAnalysis detectOperation(const LoopPatternAnalysis &loopAnalysis,
                                    const std::vector<std::string> &scalarParams,
                                    const std::map<std::string, std::vector<std::string>> &arrayDims);

private:
    std::vector<std::unique_ptr<OperationMatcher>> matchers;
};

#endif // PATTERN_DETECTOR_H