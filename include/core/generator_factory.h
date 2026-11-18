#ifndef GENERATOR_FACTORY_H
#define GENERATOR_FACTORY_H

#include "core/pattern_detector.h"
#include "generators/core/vector_generator.h"
#include "generators/math/matmul_generator.h"
#include "generators/layers/conv_generator.h"
#include "generators/layers/pool_generator.h"
#include "generators/transforms/reshape_generator.h"
#include "generators/transforms/resize_generator.h"
#include "generators/activations/elementwise_generator.h"
#include "generators/activations/softmax_generator.h"
#include <memory>
#include <unordered_map>

class GeneratorFactory {
public:
    static GeneratorFactory& getInstance();
    std::unique_ptr<VectorGenerator> createGenerator(OperationType type);
};

#endif // GENERATOR_FACTORY_H