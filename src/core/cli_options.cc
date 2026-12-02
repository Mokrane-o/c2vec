#include "core/cli_options.h"

llvm::cl::OptionCategory C2vecToolCategory(C2VEC_TOOL_NAME "-tool");

llvm::cl::opt<bool> Verbose("verbose",
    llvm::cl::desc("Print conversion progress and status messages"),
    llvm::cl::cat(C2vecToolCategory),
    llvm::cl::init(false));

llvm::cl::opt<bool> EnableConv("enable-conv",
    llvm::cl::desc("Enable convolution conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableMatmul("enable-matmul",
    llvm::cl::desc("Enable matmul/GEMM conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableElementwise("enable-elementwise",
    llvm::cl::desc("Enable general element-wise conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> DisableAllRVV("disable-all-rvv",
    llvm::cl::desc("Disable all RVV conversions (use --enable-* to re-enable specific ops)"),
    llvm::cl::init(false));

llvm::cl::opt<bool> EnableMaxpool("enable-maxpool",
    llvm::cl::desc("Enable maxpool conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableRelu("enable-relu",
    llvm::cl::desc("Enable ReLU conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableSigmoid("enable-sigmoid",
    llvm::cl::desc("Enable Sigmoid conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableSilu("enable-silu",
    llvm::cl::desc("Enable SiLU conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableReshape("enable-reshape",
    llvm::cl::desc("Enable Reshape conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableResize("enable-resize",
    llvm::cl::desc("Enable Resize conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableSlice("enable-slice",
    llvm::cl::desc("Enable Slice conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableTranspose("enable-transpose",
    llvm::cl::desc("Enable Transpose conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableSoftmax("enable-softmax",
    llvm::cl::desc("Enable Softmax conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableConcat("enable-concat",
    llvm::cl::desc("Enable Concat conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> EnableSplit("enable-split",
    llvm::cl::desc("Enable Split conversion"),
    llvm::cl::init(true));

llvm::cl::opt<bool> ConvFast3x3S1("conv-fast-3x3-s1",
    llvm::cl::desc("Enable specialized conv fast path for 3x3, stride=1, dilation=1 interior tiles"),
    llvm::cl::init(true));

llvm::cl::opt<int> ConvUnrollBudget("conv-unroll-budget",
    llvm::cl::desc("Convolution unroll register budget (default: 16). Set 0 for adaptive defaults."),
    llvm::cl::init(16));

llvm::cl::opt<int> SoftmaxAxis("softmax-axis",
    llvm::cl::desc("Override Softmax reduction axis (default: 1)"),
    llvm::cl::init(1));
