#ifndef C2VEC_SVE_MATH_H
#define C2VEC_SVE_MATH_H

// Runtime support for the shared kernel generators. SVE has no vector libm
// instructions: transcendental helpers pack active lanes and call scalar libm.
#include <arm_sve.h>
#include <math.h>
#include <stdint.h>
#include <stddef.h>

#define C2SVE_CONST_F16_PTR(p) ((const float16_t *)(p))
#define C2SVE_F16_PTR(p) ((float16_t *)(p))

static inline size_t c2sve_setvl(size_t remaining, size_t lanes) {
    return remaining < lanes ? remaining : lanes;
}

static inline svint8_t c2sve_load_masked_strided_s8(svbool_t mask, const int8_t *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    int8_t packed[svcntb()];
    uint8_t enabled[svcntb()];
    svst1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), enabled, svsel_u8(pg, svdup_n_u8(1), svdup_n_u8(0)));
    for (size_t lane = 0; lane < vl; ++lane)
        packed[lane] = enabled[lane] ? *(const int8_t *)((const char *)base + (ptrdiff_t)lane * stride) : 0;
    return svld1_s8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svint8_t c2sve_load_strided_s8(const int8_t *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_s8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_s8(int8_t *base, ptrdiff_t stride, svint8_t value, size_t vl) {
    int8_t packed[svcntb()];
    svst1_s8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane)
        *(int8_t *)((char *)base + (ptrdiff_t)lane * stride) = packed[lane];
}
static inline svint8_t c2sve_gather_s8(const int8_t *base, svuint8_t offsets, size_t vl) {
    uint8_t indices[svcntb()];
    int8_t packed[svcntb()];
    svst1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = *(const int8_t *)((const char *)base + indices[lane]);
    return svld1_s8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline void c2sve_scatter_s8(int8_t *base, svuint8_t offsets, svint8_t value, size_t vl) {
    uint8_t indices[svcntb()];
    int8_t packed[svcntb()];
    svst1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    svst1_s8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) *(int8_t *)((char *)base + indices[lane]) = packed[lane];
}

static inline svuint8_t c2sve_load_masked_strided_u8(svbool_t mask, const uint8_t *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    uint8_t packed[svcntb()];
    uint8_t enabled[svcntb()];
    svst1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), enabled, svsel_u8(pg, svdup_n_u8(1), svdup_n_u8(0)));
    for (size_t lane = 0; lane < vl; ++lane)
        packed[lane] = enabled[lane] ? *(const uint8_t *)((const char *)base + (ptrdiff_t)lane * stride) : 0;
    return svld1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svuint8_t c2sve_load_strided_u8(const uint8_t *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_u8(uint8_t *base, ptrdiff_t stride, svuint8_t value, size_t vl) {
    uint8_t packed[svcntb()];
    svst1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane)
        *(uint8_t *)((char *)base + (ptrdiff_t)lane * stride) = packed[lane];
}
static inline svuint8_t c2sve_gather_u8(const uint8_t *base, svuint8_t offsets, size_t vl) {
    uint8_t indices[svcntb()];
    uint8_t packed[svcntb()];
    svst1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = *(const uint8_t *)((const char *)base + indices[lane]);
    return svld1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline void c2sve_scatter_u8(uint8_t *base, svuint8_t offsets, svuint8_t value, size_t vl) {
    uint8_t indices[svcntb()];
    uint8_t packed[svcntb()];
    svst1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    svst1_u8(svwhilelt_b8_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) *(uint8_t *)((char *)base + indices[lane]) = packed[lane];
}

static inline svint16_t c2sve_load_masked_strided_s16(svbool_t mask, const int16_t *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    int16_t packed[svcnth()];
    uint16_t enabled[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), enabled, svsel_u16(pg, svdup_n_u16(1), svdup_n_u16(0)));
    for (size_t lane = 0; lane < vl; ++lane)
        packed[lane] = enabled[lane] ? *(const int16_t *)((const char *)base + (ptrdiff_t)lane * stride) : 0;
    return svld1_s16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svint16_t c2sve_load_strided_s16(const int16_t *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_s16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_s16(int16_t *base, ptrdiff_t stride, svint16_t value, size_t vl) {
    int16_t packed[svcnth()];
    svst1_s16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane)
        *(int16_t *)((char *)base + (ptrdiff_t)lane * stride) = packed[lane];
}
static inline svint16_t c2sve_gather_s16(const int16_t *base, svuint16_t offsets, size_t vl) {
    uint16_t indices[svcnth()];
    int16_t packed[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = *(const int16_t *)((const char *)base + indices[lane]);
    return svld1_s16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline void c2sve_scatter_s16(int16_t *base, svuint16_t offsets, svint16_t value, size_t vl) {
    uint16_t indices[svcnth()];
    int16_t packed[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    svst1_s16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) *(int16_t *)((char *)base + indices[lane]) = packed[lane];
}

static inline svuint16_t c2sve_load_masked_strided_u16(svbool_t mask, const uint16_t *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    uint16_t packed[svcnth()];
    uint16_t enabled[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), enabled, svsel_u16(pg, svdup_n_u16(1), svdup_n_u16(0)));
    for (size_t lane = 0; lane < vl; ++lane)
        packed[lane] = enabled[lane] ? *(const uint16_t *)((const char *)base + (ptrdiff_t)lane * stride) : 0;
    return svld1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svuint16_t c2sve_load_strided_u16(const uint16_t *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_u16(uint16_t *base, ptrdiff_t stride, svuint16_t value, size_t vl) {
    uint16_t packed[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane)
        *(uint16_t *)((char *)base + (ptrdiff_t)lane * stride) = packed[lane];
}
static inline svuint16_t c2sve_gather_u16(const uint16_t *base, svuint16_t offsets, size_t vl) {
    uint16_t indices[svcnth()];
    uint16_t packed[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = *(const uint16_t *)((const char *)base + indices[lane]);
    return svld1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline void c2sve_scatter_u16(uint16_t *base, svuint16_t offsets, svuint16_t value, size_t vl) {
    uint16_t indices[svcnth()];
    uint16_t packed[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) *(uint16_t *)((char *)base + indices[lane]) = packed[lane];
}

static inline svfloat16_t c2sve_load_masked_strided_f16(svbool_t mask, const float16_t *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    float16_t packed[svcnth()];
    uint16_t enabled[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), enabled, svsel_u16(pg, svdup_n_u16(1), svdup_n_u16(0)));
    for (size_t lane = 0; lane < vl; ++lane)
        packed[lane] = enabled[lane] ? *(const float16_t *)((const char *)base + (ptrdiff_t)lane * stride) : 0;
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t c2sve_load_strided_f16(const float16_t *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_f16(float16_t *base, ptrdiff_t stride, svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane)
        *(float16_t *)((char *)base + (ptrdiff_t)lane * stride) = packed[lane];
}
static inline svfloat16_t c2sve_gather_f16(const float16_t *base, svuint16_t offsets, size_t vl) {
    uint16_t indices[svcnth()];
    float16_t packed[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = *(const float16_t *)((const char *)base + indices[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline void c2sve_scatter_f16(float16_t *base, svuint16_t offsets, svfloat16_t value, size_t vl) {
    uint16_t indices[svcnth()];
    float16_t packed[svcnth()];
    svst1_u16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), indices, offsets);
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) *(float16_t *)((char *)base + indices[lane]) = packed[lane];
}
static inline svfloat16_t c2sve_reduce_max_f16(svfloat16_t value, svfloat16_t seed, size_t vl) {
    float16_t initial = svlastb_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)1), seed);
    return svdup_n_f16(fmaxf(initial, svmaxnmv_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), value)));
}
static inline svfloat16_t sve_exp_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = expf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_sin_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = sinf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_cos_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = cosf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_tan_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = tanf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_sinh_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = sinhf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_cosh_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = coshf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_tanh_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = tanhf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_sqrt_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = sqrtf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_log_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = logf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_log2_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = log2f(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_log10_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = log10f(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_abs_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = fabsf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_floor_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = floorf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_ceil_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = ceilf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_round_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = roundf(packed[lane]);
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_sigmoid_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = 1.0 / (1.0 + expf(-packed[lane]));
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat16_t sve_silu_f16(svfloat16_t value, size_t vl) {
    float16_t packed[svcnth()];
    svst1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = packed[lane] / (1.0 + expf(-packed[lane]));
    return svld1_f16(svwhilelt_b16_u64((uint64_t)0, (uint64_t)vl), packed);
}

static inline svint32_t c2sve_load_masked_strided_s32(svbool_t mask, const int32_t *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    return svld1_gather_s32offset_s32(pg, base, svindex_s32(0, stride));
}
static inline svint32_t c2sve_load_strided_s32(const int32_t *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_s32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_s32(int32_t *base, ptrdiff_t stride, svint32_t value, size_t vl) {
    svst1_scatter_s32offset_s32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, svindex_s32(0, stride), value);
}
static inline svint32_t c2sve_gather_s32(const int32_t *base, svuint32_t offsets, size_t vl) {
    return svld1_gather_u32offset_s32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, offsets);
}
static inline void c2sve_scatter_s32(int32_t *base, svuint32_t offsets, svint32_t value, size_t vl) {
    svst1_scatter_u32offset_s32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, offsets, value);
}

static inline svuint32_t c2sve_load_masked_strided_u32(svbool_t mask, const uint32_t *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    return svld1_gather_s32offset_u32(pg, base, svindex_s32(0, stride));
}
static inline svuint32_t c2sve_load_strided_u32(const uint32_t *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_u32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_u32(uint32_t *base, ptrdiff_t stride, svuint32_t value, size_t vl) {
    svst1_scatter_s32offset_u32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, svindex_s32(0, stride), value);
}
static inline svuint32_t c2sve_gather_u32(const uint32_t *base, svuint32_t offsets, size_t vl) {
    return svld1_gather_u32offset_u32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, offsets);
}
static inline void c2sve_scatter_u32(uint32_t *base, svuint32_t offsets, svuint32_t value, size_t vl) {
    svst1_scatter_u32offset_u32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, offsets, value);
}

static inline svfloat32_t c2sve_load_masked_strided_f32(svbool_t mask, const float *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    return svld1_gather_s32offset_f32(pg, base, svindex_s32(0, stride));
}
static inline svfloat32_t c2sve_load_strided_f32(const float *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_f32(float *base, ptrdiff_t stride, svfloat32_t value, size_t vl) {
    svst1_scatter_s32offset_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, svindex_s32(0, stride), value);
}
static inline svfloat32_t c2sve_gather_f32(const float *base, svuint32_t offsets, size_t vl) {
    return svld1_gather_u32offset_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, offsets);
}
static inline void c2sve_scatter_f32(float *base, svuint32_t offsets, svfloat32_t value, size_t vl) {
    svst1_scatter_u32offset_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), base, offsets, value);
}
static inline svfloat32_t c2sve_reduce_max_f32(svfloat32_t value, svfloat32_t seed, size_t vl) {
    float initial = svlastb_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)1), seed);
    return svdup_n_f32(fmaxf(initial, svmaxnmv_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), value)));
}
static inline svfloat32_t sve_exp_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = expf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_sin_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = sinf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_cos_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = cosf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_tan_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = tanf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_sinh_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = sinhf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_cosh_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = coshf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_tanh_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = tanhf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_sqrt_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = sqrtf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_log_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = logf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_log2_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = log2f(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_log10_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = log10f(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_abs_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = fabsf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_floor_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = floorf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_ceil_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = ceilf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_round_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = roundf(packed[lane]);
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_sigmoid_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = 1.0 / (1.0 + expf(-packed[lane]));
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat32_t sve_silu_f32(svfloat32_t value, size_t vl) {
    float packed[svcntw()];
    svst1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = packed[lane] / (1.0 + expf(-packed[lane]));
    return svld1_f32(svwhilelt_b32_u64((uint64_t)0, (uint64_t)vl), packed);
}

static inline svint64_t c2sve_load_masked_strided_s64(svbool_t mask, const int64_t *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    return svld1_gather_s64offset_s64(pg, base, svindex_s64(0, stride));
}
static inline svint64_t c2sve_load_strided_s64(const int64_t *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_s64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_s64(int64_t *base, ptrdiff_t stride, svint64_t value, size_t vl) {
    svst1_scatter_s64offset_s64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, svindex_s64(0, stride), value);
}
static inline svint64_t c2sve_gather_s64(const int64_t *base, svuint64_t offsets, size_t vl) {
    return svld1_gather_u64offset_s64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, offsets);
}
static inline void c2sve_scatter_s64(int64_t *base, svuint64_t offsets, svint64_t value, size_t vl) {
    svst1_scatter_u64offset_s64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, offsets, value);
}

static inline svuint64_t c2sve_load_masked_strided_u64(svbool_t mask, const uint64_t *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    return svld1_gather_s64offset_u64(pg, base, svindex_s64(0, stride));
}
static inline svuint64_t c2sve_load_strided_u64(const uint64_t *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_u64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_u64(uint64_t *base, ptrdiff_t stride, svuint64_t value, size_t vl) {
    svst1_scatter_s64offset_u64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, svindex_s64(0, stride), value);
}
static inline svuint64_t c2sve_gather_u64(const uint64_t *base, svuint64_t offsets, size_t vl) {
    return svld1_gather_u64offset_u64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, offsets);
}
static inline void c2sve_scatter_u64(uint64_t *base, svuint64_t offsets, svuint64_t value, size_t vl) {
    svst1_scatter_u64offset_u64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, offsets, value);
}

static inline svfloat64_t c2sve_load_masked_strided_f64(svbool_t mask, const double *base, ptrdiff_t stride, size_t vl) {
    svbool_t pg = svand_b_z(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), mask, mask);
    return svld1_gather_s64offset_f64(pg, base, svindex_s64(0, stride));
}
static inline svfloat64_t c2sve_load_strided_f64(const double *base, ptrdiff_t stride, size_t vl) {
    return c2sve_load_masked_strided_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, stride, vl);
}
static inline void c2sve_store_strided_f64(double *base, ptrdiff_t stride, svfloat64_t value, size_t vl) {
    svst1_scatter_s64offset_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, svindex_s64(0, stride), value);
}
static inline svfloat64_t c2sve_gather_f64(const double *base, svuint64_t offsets, size_t vl) {
    return svld1_gather_u64offset_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, offsets);
}
static inline void c2sve_scatter_f64(double *base, svuint64_t offsets, svfloat64_t value, size_t vl) {
    svst1_scatter_u64offset_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), base, offsets, value);
}
static inline svfloat64_t c2sve_reduce_max_f64(svfloat64_t value, svfloat64_t seed, size_t vl) {
    double initial = svlastb_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)1), seed);
    return svdup_n_f64(fmax(initial, svmaxnmv_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), value)));
}
static inline svfloat64_t sve_exp_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = exp(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_sin_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = sin(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_cos_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = cos(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_tan_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = tan(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_sinh_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = sinh(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_cosh_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = cosh(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_tanh_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = tanh(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_sqrt_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = sqrt(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_log_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = log(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_log2_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = log2(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_log10_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = log10(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_abs_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = fabs(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_floor_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = floor(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_ceil_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = ceil(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_round_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = round(packed[lane]);
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_sigmoid_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = 1.0 / (1.0 + exp(-packed[lane]));
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}
static inline svfloat64_t sve_silu_f64(svfloat64_t value, size_t vl) {
    double packed[svcntd()];
    svst1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed, value);
    for (size_t lane = 0; lane < vl; ++lane) packed[lane] = packed[lane] / (1.0 + exp(-packed[lane]));
    return svld1_f64(svwhilelt_b64_u64((uint64_t)0, (uint64_t)vl), packed);
}

#endif
