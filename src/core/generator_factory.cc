#include "core/generator_factory.h"
#include "generators/layers/conv_generator.h"
#include "generators/layers/deep_conv_generator.h"
#include "generators/layers/pool_generator.h"
#include "generators/activations/elementwise_generator.h"
#include "generators/activations/relu_generator.h"
#include "generators/activations/sigmoid_generator.h"
#include "generators/activations/silu_generator.h"
#include "generators/math/matmul_generator.h"
#include "generators/transforms/reshape_generator.h"
#include "generators/transforms/resize_generator.h"
#include "generators/transforms/slice_generator.h"
#include "generators/transforms/transpose_generator.h"
#include "utils/codegen_config.h"

GeneratorFactory& GeneratorFactory::getInstance() {
    static GeneratorFactory instance;
    return instance;
}

std::unique_ptr<VectorGenerator> GeneratorFactory::createGenerator(OperationType type) {
    // FIXED
    switch (type) {
        case OperationType::GROUPED_CONV:
            if (!CodegenConfig::convEnabled() && !CodegenConfig::elementwiseEnabled()) return nullptr;
            return std::make_unique<DeepConvGenerator>();

        case OperationType::CONVOLUTION:
            if (!CodegenConfig::convEnabled() && !CodegenConfig::elementwiseEnabled()) return nullptr;
            return std::make_unique<ConvGenerator>();
        case OperationType::MAXPOOL:
            if (!CodegenConfig::maxpoolEnabled()) return nullptr;
            return std::make_unique<PoolGenerator>();
        case OperationType::ELEMENTWISE_OP:
            if (!CodegenConfig::elementwiseEnabled()) return nullptr;
            return std::make_unique<ElementWiseGenerator>();
        case OperationType::RELU:
            if (!CodegenConfig::reluEnabled() && !CodegenConfig::elementwiseEnabled()) return nullptr;
            return std::make_unique<ReLUGenerator>();
        case OperationType::SIGMOID:
            if (!CodegenConfig::sigmoidEnabled() && !CodegenConfig::elementwiseEnabled()) return nullptr;
            return std::make_unique<SigmoidGenerator>();
        case OperationType::SILU:
            if (!CodegenConfig::siluEnabled() && !CodegenConfig::elementwiseEnabled()) return nullptr;
            return std::make_unique<SiLUGenerator>();
        case OperationType::MATMUL:
        case OperationType::GEMM:
            if (!CodegenConfig::matmulEnabled()) return nullptr;
            return std::make_unique<MatMulGenerator>();
        case OperationType::RESHAPE:
            if (!CodegenConfig::reshapeEnabled()) return nullptr;
            return std::make_unique<ReshapeGenerator>();
        case OperationType::RESIZE:
            if (!CodegenConfig::resizeEnabled()) return nullptr;
            return std::make_unique<ResizeGenerator>();
        case OperationType::SLICE:
            if (!CodegenConfig::sliceEnabled()) return nullptr;
            return std::make_unique<SliceGenerator>();
        case OperationType::TRANSPOSE:
            if (!CodegenConfig::transposeEnabled()) return nullptr;
            return std::make_unique<TransposeGenerator>();
        default:
            return nullptr;
    }
}