#ifndef C2VEC_VECTOR_GENERATOR_H
#define C2VEC_VECTOR_GENERATOR_H

#ifdef C2VEC_TARGET_SVE
#include "sve_generator.h"
using VectorGenerator = SVEGenerator;
using TypeMapper = SVETypeMapper;
#else
#include "rvv_generator.h"
using VectorGenerator = RVVGenerator;
#endif

#endif
