#ifndef C2VEC_TEST_MODEL_ARM_SVE_H
#define C2VEC_TEST_MODEL_ARM_SVE_H
#include <stdint.h>
#include <math.h>
#include <stddef.h>
#ifndef MODEL_BYTES
#define MODEL_BYTES 16
#endif
// Test-only model of the ACLE subset emitted by kernels.c, up to 2048 bits.
typedef uint64_t svbool_t;
typedef struct { float v[64]; } svfloat32_t;
typedef struct { int32_t v[64]; } svint32_t;
typedef struct { uint32_t v[64]; } svuint32_t;
static inline uint64_t svcntw(void) { return MODEL_BYTES / 4; }
static inline svbool_t svwhilelt_b32_u64(uint64_t i, uint64_t n) {
    uint64_t count = n > i ? n-i : 0;
    if (count > svcntw()) count = svcntw();
    return count == 64 ? UINT64_MAX : ((UINT64_C(1) << count) - 1);
}
#define ACTIVE(p,i) (((p) >> (i)) & 1)
static inline svbool_t svptrue_b32(void) { return svwhilelt_b32_u64(0, svcntw()); }
static inline uint64_t svcntp_b32(svbool_t p, svbool_t a) { return __builtin_popcountll(p & a); }
static inline svbool_t svand_b_z(svbool_t p, svbool_t a, svbool_t b) { return p & a & b; }
static inline svfloat32_t svdup_n_f32(float x) {
    svfloat32_t r = {0}; for (int i=0;i<svcntw();i++) r.v[i]=x; return r;
}
static inline svfloat32_t svld1_f32(svbool_t p, const float *x) {
    svfloat32_t r = {0}; for (int i=0;i<svcntw();i++) if(ACTIVE(p,i)) r.v[i]=x[i]; return r;
}
static inline void svst1_f32(svbool_t p, float *x, svfloat32_t a) {
    for (int i=0;i<svcntw();i++) if(ACTIVE(p,i)) x[i]=a.v[i];
}
static inline svint32_t svindex_s32(int32_t start, int32_t step) {
    svint32_t r={0}; for(int i=0;i<svcntw();i++) r.v[i]=start+i*step; return r;
}
static inline svfloat32_t svld1_gather_s32offset_f32(svbool_t p, const float *base, svint32_t offsets) {
    svfloat32_t r={0};
    for(int i=0;i<svcntw();i++) if(ACTIVE(p,i)) r.v[i]=*(const float*)((const char*)base+offsets.v[i]);
    return r;
}
static inline void svst1_scatter_s32offset_f32(svbool_t p, float *base, svint32_t offsets, svfloat32_t a) {
    for(int i=0;i<svcntw();i++) if(ACTIVE(p,i)) *(float*)((char*)base+offsets.v[i])=a.v[i];
}
static inline svfloat32_t svmla_n_f32_m(svbool_t p, svfloat32_t a, svfloat32_t b, float s) {
    for (int i=0;i<svcntw();i++) if(ACTIVE(p,i)) a.v[i]=fmaf(b.v[i],s,a.v[i]); return a;
}
static inline float svlastb_f32(svbool_t p, svfloat32_t a) {
    float r=0; for (int i=0;i<svcntw();i++) if(ACTIVE(p,i)) r=a.v[i]; return r;
}
static inline float svaddv_f32(svbool_t p, svfloat32_t a) {
    float r=0; for (int i=0;i<svcntw();i++) if(ACTIVE(p,i)) r+=a.v[i]; return r;
}
#define MODEL_BINARY(op,expr) \
static inline svfloat32_t sv##op##_f32_x(svbool_t p, svfloat32_t a, svfloat32_t b) { \
    for(int i=0;i<svcntw();i++) if(ACTIVE(p,i)) a.v[i]=(expr); return a; \
} \
static inline svfloat32_t sv##op##_n_f32_x(svbool_t p, svfloat32_t a, float s) { \
    return sv##op##_f32_x(p,a,svdup_n_f32(s)); \
}
MODEL_BINARY(add, a.v[i]+b.v[i])
MODEL_BINARY(sub, a.v[i]-b.v[i])
MODEL_BINARY(mul, a.v[i]*b.v[i])
MODEL_BINARY(div, a.v[i]/b.v[i])
MODEL_BINARY(maxnm, fmaxf(a.v[i],b.v[i]))
static inline svuint32_t svindex_u32(uint32_t start, uint32_t step) {
    svuint32_t r={0}; for(int i=0;i<svcntw();i++) r.v[i]=start+i*step; return r;
}
static inline svint32_t svreinterpret_s32_u32(svuint32_t a) {
    svint32_t r={0}; for(int i=0;i<svcntw();i++) r.v[i]=(int32_t)a.v[i]; return r;
}
static inline svint32_t svadd_n_s32_x(svbool_t p, svint32_t a, int32_t s) {
    for(int i=0;i<svcntw();i++) if(ACTIVE(p,i)) a.v[i]+=s; return a;
}
static inline svbool_t svcmpge_n_s32(svbool_t p, svint32_t a, int32_t s) {
    svbool_t r=0; for(int i=0;i<svcntw();i++) if(ACTIVE(p,i) && a.v[i]>=s) r|=UINT64_C(1)<<i; return r;
}
static inline svbool_t svcmplt_n_s32(svbool_t p, svint32_t a, int32_t s) {
    svbool_t r=0; for(int i=0;i<svcntw();i++) if(ACTIVE(p,i) && a.v[i]<s) r|=UINT64_C(1)<<i; return r;
}
#endif
