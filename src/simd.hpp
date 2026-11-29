// Thin SIMD wrappers. Included only by the ISA-specific translation units,
// each of which defines PRS_ISA_NS to a unique namespace name first.
#pragma once
#include <cmath>
#if defined(PRS_USE_AVX512) || defined(PRS_USE_AVX2)
#include <immintrin.h>
#endif

#ifndef PRS_ISA_NS
#error "define PRS_ISA_NS before including simd.hpp"
#endif

namespace PRS_ISA_NS {

#if defined(PRS_USE_AVX512)
struct S {
    using V = __m512d;
    using M = __mmask8;
    static constexpr int W = 8;
    static V set1(double x) { return _mm512_set1_pd(x); }
    static V zero() { return _mm512_setzero_pd(); }
    static V loadu(const double* p) { return _mm512_loadu_pd(p); }
    static void storeu(double* p, V v) { _mm512_storeu_pd(p, v); }
    static V add(V a, V b) { return _mm512_add_pd(a, b); }
    static V sub(V a, V b) { return _mm512_sub_pd(a, b); }
    static V mul(V a, V b) { return _mm512_mul_pd(a, b); }
    static V div(V a, V b) { return _mm512_div_pd(a, b); }
    static V sqrt(V a) { return _mm512_sqrt_pd(a); }
    static V fmadd(V a, V b, V c) { return _mm512_fmadd_pd(a, b, c); }   // a*b + c
    static V fmsub(V a, V b, V c) { return _mm512_fmsub_pd(a, b, c); }   // a*b - c
    static V fnmadd(V a, V b, V c) { return _mm512_fnmadd_pd(a, b, c); } // c - a*b
    static V round(V a) { return _mm512_roundscale_pd(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
    static V floor(V a) { return _mm512_roundscale_pd(a, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC); }
    static M gt(V a, V b) { return _mm512_cmp_pd_mask(a, b, _CMP_GT_OQ); }
    static M lt(V a, V b) { return _mm512_cmp_pd_mask(a, b, _CMP_LT_OQ); }
    static M mand(M a, M b) { return (M)(a & b); }
    static V select(M m, V if_false, V if_true) { return _mm512_mask_blend_pd(m, if_false, if_true); }
    static V neg_if(M m, V x) { return _mm512_mask_sub_pd(x, m, _mm512_setzero_pd(), x); }
    // r = sqrt(x), ir = 1/r, iq = 1/(r + z) for x, z > 0, all to ~1-2 ulp.
    // rsqrt14/rcp14 (14 bits) + two Newton steps each: no div/sqrt units involved.
    static void radial(V x, V z, V& r, V& ir, V& iq) {
        const V h = _mm512_mul_pd(_mm512_set1_pd(0.5), x);
        const V c15 = _mm512_set1_pd(1.5), one = _mm512_set1_pd(1.0);
        V y = _mm512_rsqrt14_pd(x);
        y = _mm512_mul_pd(y, _mm512_fnmadd_pd(h, _mm512_mul_pd(y, y), c15));
        y = _mm512_mul_pd(y, _mm512_fnmadd_pd(h, _mm512_mul_pd(y, y), c15));
        ir = y;
        r = _mm512_mul_pd(x, y);
        const V t = _mm512_add_pd(r, z);
        V u = _mm512_rcp14_pd(t);
        u = _mm512_fmadd_pd(u, _mm512_fnmadd_pd(t, u, one), u);
        u = _mm512_fmadd_pd(u, _mm512_fnmadd_pd(t, u, one), u);
        iq = u;
    }
};
#elif defined(PRS_USE_AVX2)
struct S {
    using V = __m256d;
    using M = __m256d;
    static constexpr int W = 4;
    static V set1(double x) { return _mm256_set1_pd(x); }
    static V zero() { return _mm256_setzero_pd(); }
    static V loadu(const double* p) { return _mm256_loadu_pd(p); }
    static void storeu(double* p, V v) { _mm256_storeu_pd(p, v); }
    static V add(V a, V b) { return _mm256_add_pd(a, b); }
    static V sub(V a, V b) { return _mm256_sub_pd(a, b); }
    static V mul(V a, V b) { return _mm256_mul_pd(a, b); }
    static V div(V a, V b) { return _mm256_div_pd(a, b); }
    static V sqrt(V a) { return _mm256_sqrt_pd(a); }
    static V fmadd(V a, V b, V c) { return _mm256_fmadd_pd(a, b, c); }
    static V fmsub(V a, V b, V c) { return _mm256_fmsub_pd(a, b, c); }
    static V fnmadd(V a, V b, V c) { return _mm256_fnmadd_pd(a, b, c); }
    static V round(V a) { return _mm256_round_pd(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC); }
    static V floor(V a) { return _mm256_floor_pd(a); }
    static M gt(V a, V b) { return _mm256_cmp_pd(a, b, _CMP_GT_OQ); }
    static M lt(V a, V b) { return _mm256_cmp_pd(a, b, _CMP_LT_OQ); }
    static M mand(M a, M b) { return _mm256_and_pd(a, b); }
    static V select(M m, V if_false, V if_true) { return _mm256_blendv_pd(if_false, if_true, m); }
    static V neg_if(M m, V x) { return _mm256_xor_pd(x, _mm256_and_pd(m, _mm256_set1_pd(-0.0))); }
    // r = sqrt(x), ir = 1/r, iq = 1/(r + z): one sqrt and ONE division.
    static void radial(V x, V z, V& r, V& ir, V& iq) {
        r = sqrt(x);
        const V t = add(r, z);
        const V d = div(set1(1.0), mul(r, t));
        ir = mul(d, t);
        iq = mul(d, r);
    }
};
#else
struct S {
    using V = double;
    using M = bool;
    static constexpr int W = 1;
    static V set1(double x) { return x; }
    static V zero() { return 0.0; }
    static V loadu(const double* p) { return *p; }
    static void storeu(double* p, V v) { *p = v; }
    static V add(V a, V b) { return a + b; }
    static V sub(V a, V b) { return a - b; }
    static V mul(V a, V b) { return a * b; }
    static V div(V a, V b) { return a / b; }
    static V sqrt(V a) { return std::sqrt(a); }
    // plain mul+add: std::fma is software-emulated on CPUs without FMA
    static V fmadd(V a, V b, V c) { return a * b + c; }
    static V fmsub(V a, V b, V c) { return a * b - c; }
    static V fnmadd(V a, V b, V c) { return c - a * b; }
    static V round(V a) { return std::nearbyint(a); }
    static V floor(V a) { return std::floor(a); }
    static M gt(V a, V b) { return a > b; }
    static M lt(V a, V b) { return a < b; }
    static M mand(M a, M b) { return a && b; }
    static V select(M m, V if_false, V if_true) { return m ? if_true : if_false; }
    static V neg_if(M m, V x) { return m ? -x : x; }
    // r = sqrt(x), ir = 1/r, iq = 1/(r + z): one sqrt and ONE division.
    static void radial(V x, V z, V& r, V& ir, V& iq) {
        r = sqrt(x);
        const V t = add(r, z);
        const V d = div(set1(1.0), mul(r, t));
        ir = mul(d, t);
        iq = mul(d, r);
    }
};
#endif

using V = S::V;
using Msk = S::M;

// sin and cos of x. Cody-Waite reduction by pi/2 (Cephes constants, the first
// part has 27 trailing zero bits so q*DP1 is exact for |q| < 2^26, i.e.
// |x| < ~1e8) followed by Cephes minimax polynomials on [-pi/4, pi/4].
// Max error ~1 ulp relative for |x| up to ~1e6, tested in tests/.
static inline void sincos(V x, V& s, V& c) {
    const V q = S::round(S::mul(x, S::set1(0.63661977236758134308)));
    V r = S::fnmadd(q, S::set1(1.57079625129699707031e+00), x);
    r = S::fnmadd(q, S::set1(7.54978941586159635336e-08), r);
    r = S::fnmadd(q, S::set1(5.39030285815811905290e-15), r);
    const V zz = S::mul(r, r);

    V ps = S::set1(1.58962301576546568060e-10);
    ps = S::fmadd(ps, zz, S::set1(-2.50507477628578072866e-08));
    ps = S::fmadd(ps, zz, S::set1(2.75573136213857245213e-06));
    ps = S::fmadd(ps, zz, S::set1(-1.98412698295895385996e-04));
    ps = S::fmadd(ps, zz, S::set1(8.33333333332211858878e-03));
    ps = S::fmadd(ps, zz, S::set1(-1.66666666666666307295e-01));
    ps = S::fmadd(S::mul(r, zz), ps, r);                       // r + r^3 P(r^2)

    V pc = S::set1(-1.13585365213876817300e-11);
    pc = S::fmadd(pc, zz, S::set1(2.08757008419747316778e-09));
    pc = S::fmadd(pc, zz, S::set1(-2.75573141792967388112e-07));
    pc = S::fmadd(pc, zz, S::set1(2.48015872888517045348e-05));
    pc = S::fmadd(pc, zz, S::set1(-1.38888888888730564116e-03));
    pc = S::fmadd(pc, zz, S::set1(4.16666666666665929218e-02));
    pc = S::fmadd(S::mul(zz, zz), pc, S::fnmadd(S::set1(0.5), zz, S::set1(1.0))); // 1 - z/2 + z^2 P

    // quadrant q mod 4 in {0,1,2,3}, computed in floating point
    const V q4 = S::sub(q, S::mul(S::set1(4.0), S::floor(S::mul(q, S::set1(0.25)))));
    const V odd = S::sub(q4, S::mul(S::set1(2.0), S::floor(S::mul(q4, S::set1(0.5)))));
    const Msk swap = S::gt(odd, S::set1(0.5));
    const Msk negS = S::gt(q4, S::set1(1.5));
    const Msk negC = S::mand(S::gt(q4, S::set1(0.5)), S::lt(q4, S::set1(2.5)));
    s = S::neg_if(negS, S::select(swap, ps, pc));
    c = S::neg_if(negC, S::select(swap, pc, ps));
}

} // namespace PRS_ISA_NS
