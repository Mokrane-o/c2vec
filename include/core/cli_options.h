#ifndef CORE_CLI_OPTIONS_H
#define CORE_CLI_OPTIONS_H

#include "llvm/Support/CommandLine.h"

extern llvm::cl::OptionCategory C2vecToolCategory;

extern llvm::cl::opt<bool> EnableConv;
extern llvm::cl::opt<bool> EnableMatmul;
extern llvm::cl::opt<bool> EnableElementwise;
extern llvm::cl::opt<bool> DisableAllRVV;
extern llvm::cl::opt<bool> EnableMaxpool;
extern llvm::cl::opt<bool> EnableRelu;
extern llvm::cl::opt<bool> EnableSigmoid;
extern llvm::cl::opt<bool> EnableSilu;
extern llvm::cl::opt<bool> EnableReshape;
extern llvm::cl::opt<bool> EnableResize;
extern llvm::cl::opt<bool> EnableSlice;
extern llvm::cl::opt<bool> EnableTranspose;
extern llvm::cl::opt<bool> EnableSoftmax;
extern llvm::cl::opt<bool> EnableConcat;
extern llvm::cl::opt<bool> EnableSplit;
extern llvm::cl::opt<bool> Verbose;
extern llvm::cl::opt<int> SoftmaxAxis;

// Tuning knobs
extern llvm::cl::opt<bool> ConvFast3x3S1;
extern llvm::cl::opt<int> ConvUnrollBudget;

#endif // CORE_CLI_OPTIONS_H
