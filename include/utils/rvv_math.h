// Produced by c2rvv-transformer
// Generated on: 19.10.2026 03:06:00
// Target Architecture: RISC-V Vector (RVV) SEW 16 and LMUL 1
// ------------------------------------------------------------

#ifndef RVV_MATH_H
#define RVV_MATH_H

#if defined(__riscv) || defined(__riscv_vector)
#include <riscv_vector.h>
#else
// Mock types for x86 IntelliSense to prevent C/C++(20) errors
typedef float  vfloat16m1_t;
typedef float  vfloat16m2_t;
typedef float  vfloat16m4_t;
typedef float  vfloat16m8_t;
typedef float  vfloat32m1_t;
typedef float  vfloat32m2_t;
typedef float  vfloat32m4_t;
typedef float  vfloat32m8_t;
typedef double vfloat64m1_t;
typedef double vfloat64m2_t;
typedef double vfloat64m4_t;
typedef double vfloat64m8_t;
typedef int    vint16m1_t;
typedef int    vint16m2_t;
typedef int    vint16m4_t;
typedef int    vint16m8_t;
typedef int    vint32m1_t;
typedef int    vint32m2_t;
typedef int    vint32m4_t;
typedef int    vint32m8_t;
typedef long long vint64m1_t;
typedef long long vint64m2_t;
typedef long long vint64m4_t;
typedef long long vint64m8_t;
typedef unsigned int vuint16m1_t;
typedef unsigned int vuint16m2_t;
typedef unsigned int vuint16m4_t;
typedef unsigned int vuint16m8_t;
typedef unsigned int vuint32m1_t;
typedef unsigned int vuint32m2_t;
typedef unsigned int vuint32m4_t;
typedef unsigned int vuint32m8_t;
typedef unsigned long long vuint64m1_t;
typedef unsigned long long vuint64m2_t;
typedef unsigned long long vuint64m4_t;
typedef unsigned long long vuint64m8_t;
typedef bool   vbool64_t;
typedef bool   vbool32_t;
typedef bool   vbool16_t;
typedef bool   vbool8_t;
typedef bool   vbool4_t;
typedef bool   vbool2_t;
typedef bool   vbool1_t;
#endif

#include <math.h>
#include <stddef.h>

// On older GCC RVV toolchains (e.g. GCC 12) that expose only
// unprefixed intrinsics, map __riscv_* names to legacy symbols.
#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ < 13)
#ifndef __riscv_vadd_vx_i
    #define __riscv_vadd_vx_i vadd_vx_i
#endif
#ifndef __riscv_vadd_vx_i16m1
    #define __riscv_vadd_vx_i16m1 vadd_vx_i16m1
#endif
#ifndef __riscv_vbool16_t
    #define __riscv_vbool16_t vbool16_t
#endif
#ifndef __riscv_vector
    #define __riscv_vector vector
#endif
#ifndef __riscv_vfabs_v_f
    #define __riscv_vfabs_v_f vfabs_v_f
#endif
#ifndef __riscv_vfadd_vf_f
    #define __riscv_vfadd_vf_f vfadd_vf_f
#endif
#ifndef __riscv_vfadd_vf_f16m1
    #define __riscv_vfadd_vf_f16m1 vfadd_vf_f16m1
#endif
#ifndef __riscv_vfadd_vv_f
    #define __riscv_vfadd_vv_f vfadd_vv_f
#endif
#ifndef __riscv_vfadd_vv_f16m1
    #define __riscv_vfadd_vv_f16m1 vfadd_vv_f16m1
#endif
#ifndef __riscv_vfcvt_f_x_v_f
    #define __riscv_vfcvt_f_x_v_f vfcvt_f_x_v_f
#endif
#ifndef __riscv_vfcvt_f_x_v_f16m1
    #define __riscv_vfcvt_f_x_v_f16m1 vfcvt_f_x_v_f16m1
#endif
#ifndef __riscv_vfcvt_x_f_v_i
    #define __riscv_vfcvt_x_f_v_i vfcvt_x_f_v_i
#endif
#ifndef __riscv_vfcvt_x_f_v_i16m1
    #define __riscv_vfcvt_x_f_v_i16m1 vfcvt_x_f_v_i16m1
#endif
#ifndef __riscv_vfdiv_vv_f
    #define __riscv_vfdiv_vv_f vfdiv_vv_f
#endif
#ifndef __riscv_vfdiv_vv_f16m1
    #define __riscv_vfdiv_vv_f16m1 vfdiv_vv_f16m1
#endif
#ifndef __riscv_vfloat16m1_t
    #define __riscv_vfloat16m1_t vfloat16m1_t
#endif
#ifndef __riscv_vfloat16m2_t
    #define __riscv_vfloat16m2_t vfloat16m2_t
#endif
#ifndef __riscv_vfmacc_vv_f
    #define __riscv_vfmacc_vv_f vfmacc_vv_f
#endif
#ifndef __riscv_vfmax_vf_f
    #define __riscv_vfmax_vf_f vfmax_vf_f
#endif
#ifndef __riscv_vfmax_vf_f16m1
    #define __riscv_vfmax_vf_f16m1 vfmax_vf_f16m1
#endif
#ifndef __riscv_vfmin_vf_f
    #define __riscv_vfmin_vf_f vfmin_vf_f
#endif
#ifndef __riscv_vfmin_vf_f16m1
    #define __riscv_vfmin_vf_f16m1 vfmin_vf_f16m1
#endif
#ifndef __riscv_vfmul_vf_f
    #define __riscv_vfmul_vf_f vfmul_vf_f
#endif
#ifndef __riscv_vfmul_vf_f16m1
    #define __riscv_vfmul_vf_f16m1 vfmul_vf_f16m1
#endif
#ifndef __riscv_vfmul_vv_f
    #define __riscv_vfmul_vv_f vfmul_vv_f
#endif
#ifndef __riscv_vfmul_vv_f16m1
    #define __riscv_vfmul_vv_f16m1 vfmul_vv_f16m1
#endif
#ifndef __riscv_vfmv_v_f_f
    #define __riscv_vfmv_v_f_f vfmv_v_f_f
#endif
#ifndef __riscv_vfmv_v_f_f16m1
    #define __riscv_vfmv_v_f_f16m1 vfmv_v_f_f16m1
#endif
#ifndef __riscv_vfneg_v_f
    #define __riscv_vfneg_v_f vfneg_v_f
#endif
#ifndef __riscv_vfneg_v_f16m1
    #define __riscv_vfneg_v_f16m1 vfneg_v_f16m1
#endif
#ifndef __riscv_vfnmsac_vf_f
    #define __riscv_vfnmsac_vf_f vfnmsac_vf_f
#endif
#ifndef __riscv_vfnmsac_vf_f16m1
    #define __riscv_vfnmsac_vf_f16m1 vfnmsac_vf_f16m1
#endif
#ifndef __riscv_vfsgnj_vf_f
    #define __riscv_vfsgnj_vf_f vfsgnj_vf_f
#endif
#ifndef __riscv_vfsub_vf_f
    #define __riscv_vfsub_vf_f vfsub_vf_f
#endif
#ifndef __riscv_vfsub_vf_f16m1
    #define __riscv_vfsub_vf_f16m1 vfsub_vf_f16m1
#endif
#ifndef __riscv_vfsub_vv_f
    #define __riscv_vfsub_vv_f vfsub_vv_f
#endif
#ifndef __riscv_vfsub_vv_f16m1
    #define __riscv_vfsub_vv_f16m1 vfsub_vv_f16m1
#endif
#ifndef __riscv_vint16m1_t
    #define __riscv_vint16m1_t vint16m1_t
#endif
#ifndef __riscv_vle16_v_f16m1
    #define __riscv_vle16_v_f16m1 vle16_v_f16m1
#endif
#ifndef __riscv_vreinterpret_v_i
    #define __riscv_vreinterpret_v_i vreinterpret_v_i
#endif
#ifndef __riscv_vreinterpret_v_i16m1_f16m1
    #define __riscv_vreinterpret_v_i16m1_f16m1 vreinterpret_v_i16m1_f16m1
#endif
#ifndef __riscv_vse16_v_f16m1
    #define __riscv_vse16_v_f16m1 vse16_v_f16m1
#endif
#ifndef __riscv_vsll_vx_i
    #define __riscv_vsll_vx_i vsll_vx_i
#endif
#ifndef __riscv_vsll_vx_i16m1
    #define __riscv_vsll_vx_i16m1 vsll_vx_i16m1
#endif
#ifndef __riscv_vuint16m1_t
    #define __riscv_vuint16m1_t vuint16m1_t
#endif
#endif

#if defined(__GNUC__) && !defined(__clang__) && (__GNUC__ >= 13)
typedef _Float16 __fp16;
#endif

// Legacy type aliases
#define __riscv_vfloat16m1_t vfloat16m1_t
#define __riscv_vfloat16m2_t vfloat16m2_t
#define __riscv_vint16m1_t   vint16m1_t
#define __riscv_vuint16m1_t  vuint16m1_t
#define __riscv_vbool16_t    vbool16_t

// Helper macros for type-generic intrinsics
#define VFMAX_VF(sew, lmul) __riscv_vfmax_vf_f##sew##m##lmul
#define VFMIN_VF(sew, lmul) __riscv_vfmin_vf_f##sew##m##lmul
#define VFADD_VF(sew, lmul) __riscv_vfadd_vf_f##sew##m##lmul
#define VFMUL_VF(sew, lmul) __riscv_vfmul_vf_f##sew##m##lmul
#define VFMV_V_F(sew, lmul) __riscv_vfmv_v_f_f##sew##m##lmul
#define VFNMSSAC_VF(sew, lmul) __riscv_vfnmsac_vf_f##sew##m##lmul
#define VFMACC_VV(sew, lmul) __riscv_vfmacc_vv_f##sew##m##lmul
#define VFCVT_X_F_V(sew, lmul) __riscv_vfcvt_x_f_v_i##sew##m##lmul
#define VFCVT_F_X_V(sew, lmul) __riscv_vfcvt_f_x_v_f##sew##m##lmul
#define VSLL_VX(sew, lmul) __riscv_vsll_vx_i##sew##m##lmul
#define VADD_VX(sew, lmul) __riscv_vadd_vx_i##sew##m##lmul
#define VREINTERPRET_I_TO_F(sew, lmul) __riscv_vreinterpret_v_i##sew##m##lmul##_f##sew##m##lmul
#define VFMUL_VV(sew, lmul) __riscv_vfmul_vv_f##sew##m##lmul
#define VFNEG_V(sew, lmul) __riscv_vfneg_v_f##sew##m##lmul
#define VFADD_VV(sew, lmul) __riscv_vfadd_vv_f##sew##m##lmul
#define VFSUB_VV(sew, lmul) __riscv_vfsub_vv_f##sew##m##lmul
#define VFSUB_VF(sew, lmul) __riscv_vfsub_vf_f##sew##m##lmul
#define VFDIV_VV(sew, lmul) __riscv_vfdiv_vv_f##sew##m##lmul

#define VFABS_V(sew, lmul) __riscv_vfabs_v_f##sew##m##lmul
#define VFSGNJ_VF(sew, lmul) __riscv_vfsgnj_vf_f##sew##m##lmul
// Helper for mapping scalar math functions across a vector
static inline vfloat16m1_t rvv_apply_unary_f16m1(vfloat16m1_t v_x, size_t vl, float (*scalar_fn)(float)) {
    __fp16 input[vl];
    __fp16 output[vl];
    __riscv_vse16_v_f16m1(input, v_x, vl);
    for (size_t i = 0; i < vl; ++i) {
        output[i] = (__fp16)scalar_fn((float)input[i]);
    }
    return __riscv_vle16_v_f16m1(output, vl);
}

// Activation clamp constants
#define RVV_ACTIVATION_CLAMP_MIN -10.0f
#define RVV_ACTIVATION_CLAMP_MAX 10.0f

// Exponential function
static inline vfloat16m1_t rvv_exp_f16m1(vfloat16m1_t v_x, size_t vl) {
    // Clamp input
    v_x = __riscv_vfmax_vf_f16m1(__riscv_vfmin_vf_f16m1(v_x, RVV_ACTIVATION_CLAMP_MAX, vl), RVV_ACTIVATION_CLAMP_MIN, vl);

    // k = round(x / ln2) - simple truncation
    vfloat16m1_t v_k = __riscv_vfmul_vf_f16m1(v_x, 1.44269504f, vl);
    vint16m1_t v_k_int = __riscv_vfcvt_x_f_v_i16m1(v_k, vl);
    vfloat16m1_t v_k_f = __riscv_vfcvt_f_x_v_f16m1(v_k_int, vl);
    vfloat16m1_t v_r = __riscv_vfnmsac_vf_f16m1(v_x, 0.69314718f, v_k_f, vl);

    // Horner's Method Polynomial
    vfloat16m1_t v_exp = __riscv_vfmv_v_f_f16m1(0.00833333f, vl);
    v_exp = __riscv_vfmul_vv_f16m1(v_exp, v_r, vl);
    v_exp = __riscv_vfadd_vf_f16m1(v_exp, 0.04166667f, vl);
    v_exp = __riscv_vfmul_vv_f16m1(v_exp, v_r, vl);
    v_exp = __riscv_vfadd_vf_f16m1(v_exp, 0.16666667f, vl);
    v_exp = __riscv_vfmul_vv_f16m1(v_exp, v_r, vl);
    v_exp = __riscv_vfadd_vf_f16m1(v_exp, 0.50000000f, vl);
    v_exp = __riscv_vfmul_vv_f16m1(v_exp, v_r, vl);
    v_exp = __riscv_vfadd_vf_f16m1(v_exp, 1.00000000f, vl);
    v_exp = __riscv_vfmul_vv_f16m1(v_exp, v_r, vl);
    v_exp = __riscv_vfadd_vf_f16m1(v_exp, 1.00000000f, vl);

    // 2^k
    vint16m1_t v_ieee_k = __riscv_vsll_vx_i16m1(__riscv_vadd_vx_i16m1(v_k_int, 15, vl), 10, vl);
    vfloat16m1_t v_2k = __riscv_vreinterpret_v_i16m1_f16m1(v_ieee_k);
    return __riscv_vfmul_vv_f16m1(v_exp, v_2k, vl);
}

static inline vfloat16m1_t rvv_sin_f16m1(vfloat16m1_t v_x, size_t vl) {
    return rvv_apply_unary_f16m1(v_x, vl, sinf);
}

static inline vfloat16m1_t rvv_cos_f16m1(vfloat16m1_t v_x, size_t vl) {
    return rvv_apply_unary_f16m1(v_x, vl, cosf);
}

static inline vfloat16m1_t rvv_tan_f16m1(vfloat16m1_t v_x, size_t vl) {
    return rvv_apply_unary_f16m1(v_x, vl, tanf);
}

static inline vfloat16m1_t rvv_cosh_f16m1(vfloat16m1_t v_x, size_t vl) {
    vfloat16m1_t v_neg_x = __riscv_vfneg_v_f16m1(v_x, vl);
    vfloat16m1_t v_exp_x = rvv_exp_f16m1(v_x, vl);
    vfloat16m1_t v_exp_neg_x = rvv_exp_f16m1(v_neg_x, vl);
    vfloat16m1_t v_sum = __riscv_vfadd_vv_f16m1(v_exp_x, v_exp_neg_x, vl);
    return __riscv_vfmul_vf_f16m1(v_sum, 0.5f, vl);
}

static inline vfloat16m1_t rvv_sinh_f16m1(vfloat16m1_t v_x, size_t vl) {
    vfloat16m1_t v_neg_x = __riscv_vfneg_v_f16m1(v_x, vl);
    vfloat16m1_t v_exp_x = rvv_exp_f16m1(v_x, vl);
    vfloat16m1_t v_exp_neg_x = rvv_exp_f16m1(v_neg_x, vl);
    vfloat16m1_t v_diff = __riscv_vfsub_vv_f16m1(v_exp_x, v_exp_neg_x, vl);
    return __riscv_vfmul_vf_f16m1(v_diff, 0.5f, vl);
}

static inline vfloat16m1_t rvv_tanh_f16m1(vfloat16m1_t v_x, size_t vl) {
    vfloat16m1_t v_two_x = __riscv_vfmul_vf_f16m1(v_x, 2.0f, vl);
    vfloat16m1_t v_exp_2x = rvv_exp_f16m1(v_two_x, vl);
    vfloat16m1_t v_num = __riscv_vfsub_vf_f16m1(v_exp_2x, 1.0f, vl);
    vfloat16m1_t v_den = __riscv_vfadd_vf_f16m1(v_exp_2x, 1.0f, vl);
    return __riscv_vfdiv_vv_f16m1(v_num, v_den, vl);
}

// Sigmoid function
static inline vfloat16m1_t rvv_sigmoid_f16m1(vfloat16m1_t v_x, size_t vl) {
    vfloat16m1_t v_neg_x = __riscv_vfneg_v_f16m1(v_x, vl);
    vfloat16m1_t v_exp_neg_x = rvv_exp_f16m1(v_neg_x, vl);
    vfloat16m1_t v_one = __riscv_vfmv_v_f_f16m1(1.0f, vl);
    vfloat16m1_t v_one_plus_exp = __riscv_vfadd_vv_f16m1(v_one, v_exp_neg_x, vl);
    return __riscv_vfdiv_vv_f16m1(v_one, v_one_plus_exp, vl);
}

// SiLU function
static inline vfloat16m1_t rvv_silu_f16m1(vfloat16m1_t v_x, size_t vl) {
    vfloat16m1_t v_sigmoid = rvv_sigmoid_f16m1(v_x, vl);
    return __riscv_vfmul_vv_f16m1(v_x, v_sigmoid, vl);
}

#endif
