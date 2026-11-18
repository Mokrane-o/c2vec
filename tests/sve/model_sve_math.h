#ifndef C2VEC_TEST_MODEL_SVE_MATH_H
#define C2VEC_TEST_MODEL_SVE_MATH_H
#include "arm_sve.h"
static inline size_t c2sve_setvl(size_t n, size_t lanes) { return n < lanes ? n : lanes; }
static inline svfloat32_t c2sve_load_strided_f32(const float *base, ptrdiff_t stride, size_t vl) {
    svfloat32_t r={0}; for(size_t i=0;i<vl;i++) r.v[i]=*(const float*)((const char*)base+i*stride); return r;
}
static inline void c2sve_store_strided_f32(float *base, ptrdiff_t stride, svfloat32_t a, size_t vl) {
    for(size_t i=0;i<vl;i++) *(float*)((char*)base+i*stride)=a.v[i];
}
static inline svfloat32_t c2sve_reduce_max_f32(svfloat32_t a, svfloat32_t seed, size_t vl) {
    float r=seed.v[0]; for(size_t i=0;i<vl;i++) r=fmaxf(r,a.v[i]); return svdup_n_f32(r);
}
#define MODEL_UNARY(name, expr) \
static inline svfloat32_t sve_##name##_f32(svfloat32_t a, size_t vl) { \
    for(size_t i=0;i<vl;i++) a.v[i]=(expr); return a; \
}
MODEL_UNARY(exp, expf(a.v[i]))
MODEL_UNARY(sin, sinf(a.v[i]))
MODEL_UNARY(sigmoid, 1.0f/(1.0f+expf(-a.v[i])))
MODEL_UNARY(silu, a.v[i]/(1.0f+expf(-a.v[i])))
#endif
