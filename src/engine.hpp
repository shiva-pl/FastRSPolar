// ISA-generic compute engine. Included once per ISA translation unit after
// PRS_ISA_NS and one of PRS_USE_AVX512 / PRS_USE_AVX2 (or neither) are defined.
// Deliberately uses no std:: containers/templates (see common.hpp).
#include "common.hpp"
#include "simd.hpp"
#include <cstdlib>
#include <cstddef>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace PRS_ISA_NS {

using prs::Problem;
using prs::TableView;

static inline int imin(int a, int b) { return a < b ? a : b; }
static inline int iabs(int a) { return a < 0 ? -a : a; }

// Kernel samples on the half circle for one (rho, ro) pair:
//   K = z/(i*lam*r^2) * (1 + i/(k r)) * exp(i k (r - z))
//   r^2 = (rho-ro)^2 + 4 rho ro sin^2(dphi/2) + z^2      (cancellation-free)
//   r - z = s / (r + z),  s = r^2 - z^2                  (cancellation-free)
static inline void kernel_samples(const Problem& P, const TableView& t, double rho, double ro,
                                  double* __restrict re, double* __restrict im) {
    const V d2 = S::set1((rho - ro) * (rho - ro));
    const V f = S::set1(4.0 * rho * ro);
    const V zz = S::set1(P.z);
    const V z2 = S::set1(P.z * P.z);
    const V kk = S::set1(P.k);
    const V zl = S::set1(P.z / P.lam);
    const V ik = S::set1(P.inv_kr ? 1.0 / P.k : 0.0);
    for (int q = 0; q < t.Q; q += S::W) {
        const V s = S::fmadd(f, S::loadu(t.s2 + q), d2);
        V r, ir, iq;
        S::radial(S::add(s, z2), zz, r, ir, iq);
        const V ph = S::mul(kk, S::mul(s, iq));          // k (r - z) = k s / (r + z)
        V sn, cs;
        sincos(ph, sn, cs);
        const V a = S::mul(zl, S::mul(ir, ir));
        const V b = S::mul(ik, ir);
        // (b - i)(cos + i sin) = (b cos + sin) + i (b sin - cos)
        S::storeu(re + q, S::mul(a, S::fmadd(b, cs, sn)));
        S::storeu(im + q, S::mul(a, S::fmsub(b, sn, cs)));
    }
}

// out[0..3][nb .. nb+NV*W) = sum_q T[q][n] * {re0, im0, re1, im1}[q]
// Two pupil rows share each table load (halves L2 traffic).
template <int NV>
static inline void project(const double* __restrict T, int NnPad, int Q, int nb,
                           const double* __restrict r0, const double* __restrict i0,
                           const double* __restrict r1, const double* __restrict i1,
                           double* __restrict out) {
    V a0[NV], b0[NV], a1[NV], b1[NV];
    for (int v = 0; v < NV; ++v) { a0[v] = S::zero(); b0[v] = S::zero(); a1[v] = S::zero(); b1[v] = S::zero(); }
    const double* tq = T + nb;
    for (int q = 0; q < Q; ++q, tq += NnPad) {
        const V x0 = S::set1(r0[q]), y0 = S::set1(i0[q]);
        const V x1 = S::set1(r1[q]), y1 = S::set1(i1[q]);
        for (int v = 0; v < NV; ++v) {
            const V tv = S::loadu(tq + v * S::W);
            a0[v] = S::fmadd(x0, tv, a0[v]);
            b0[v] = S::fmadd(y0, tv, b0[v]);
            a1[v] = S::fmadd(x1, tv, a1[v]);
            b1[v] = S::fmadd(y1, tv, b1[v]);
        }
    }
    for (int v = 0; v < NV; ++v) {
        S::storeu(out + 0 * NnPad + nb + v * S::W, a0[v]);
        S::storeu(out + 1 * NnPad + nb + v * S::W, b0[v]);
        S::storeu(out + 2 * NnPad + nb + v * S::W, a1[v]);
        S::storeu(out + 3 * NnPad + nb + v * S::W, b1[v]);
    }
}

// Register blocking: 4*NV accumulators + NV table vectors + 4 broadcasts.
#if defined(PRS_USE_AVX512)
static constexpr int CH = 5;   // 29 of 32 zmm
#elif defined(PRS_USE_AVX2)
static constexpr int CH = 2;   // 14 of 16 ymm
#else
static constexpr int CH = 4;
#endif

static inline void project_all(const TableView& t, int NnPad,
                               const double* r0, const double* i0,
                               const double* r1, const double* i1, double* out) {
    for (int nb = 0; nb < NnPad; nb += CH * S::W) {
        const int nv = imin(CH, (NnPad - nb) / S::W);
        switch (nv) {
            case 1: project<1>(t.T, NnPad, t.Q, nb, r0, i0, r1, i1, out); break;
            case 2: project<2>(t.T, NnPad, t.Q, nb, r0, i0, r1, i1, out); break;
            // nv <= CH, so the cases above CH are never taken for that ISA
            case 3: project<(CH >= 3 ? 3 : 1)>(t.T, NnPad, t.Q, nb, r0, i0, r1, i1, out); break;
            case 4: project<(CH >= 4 ? 4 : 1)>(t.T, NnPad, t.Q, nb, r0, i0, r1, i1, out); break;
            case 5: project<(CH >= 5 ? 5 : 1)>(t.T, NnPad, t.Q, nb, r0, i0, r1, i1, out); break;
            default: break;
        }
    }
}

static void* amalloc(size_t bytes) {
    // 64-byte aligned, portable (no std::aligned_alloc on MSVC)
    void* raw = std::malloc(bytes + 64 + sizeof(void*));
    if (!raw) return nullptr;
    uintptr_t p = (reinterpret_cast<uintptr_t>(raw) + sizeof(void*) + 63) & ~static_cast<uintptr_t>(63);
    reinterpret_cast<void**>(p)[-1] = raw;
    return reinterpret_cast<void*>(p);
}
static void afree(void* p) { if (p) std::free(reinterpret_cast<void**>(p)[-1]); }

static void run(const Problem& P) {
    const int Nn = P.nmax + 1;
    const int NnPad = P.NnPad;
    const int Nh = 2 * P.nmax + 1;
    const size_t plane = (size_t)P.n_ro * (size_t)P.n_rho;
    int nthr = P.n_threads;
#ifdef _OPENMP
    if (nthr <= 0) nthr = omp_get_max_threads();
#else
    nthr = 1;
#endif
    (void)nthr;

#pragma omp parallel num_threads(nthr)
    {
        double* buf = static_cast<double*>(amalloc(sizeof(double) * (4 * (size_t)P.Qmax + 4 * (size_t)NnPad + 2 * (size_t)Nh)));
        double* re0 = buf;
        double* im0 = re0 + P.Qmax;
        double* re1 = im0 + P.Qmax;
        double* im1 = re1 + P.Qmax;
        double* acc = im1 + P.Qmax;           // [4][NnPad]
        double* un = acc + 4 * NnPad;         // [Nh] complex

#pragma omp for schedule(dynamic, 1)
        for (int j = 0; j < P.n_ro; ++j) {
            const double ro = P.ro[j];
            for (int h = 0; h < 2 * Nh; ++h) un[h] = 0.0;
            for (int p = 0; p < P.n_pairs; ++p) {
                const TableView& t = P.tables[P.pair_tab[(size_t)j * P.n_pairs + p]];
                const int ia = 2 * p;
                const int ib = imin(2 * p + 1, P.n_rho - 1);
                kernel_samples(P, t, P.rho[ia], ro, re0, im0);
                if (ib != ia) kernel_samples(P, t, P.rho[ib], ro, re1, im1);
                else for (int q = 0; q < t.Q; ++q) { re1[q] = 0.0; im1[q] = 0.0; }
                project_all(t, NnPad, re0, im0, re1, im1, acc);

                for (int row = 0; row < 2; ++row) {
                    const int i = row == 0 ? ia : ib;
                    if (row == 1 && ib == ia) break;
                    const double* kr = acc + (2 * row) * NnPad;
                    const double* ki = acc + (2 * row + 1) * NnPad;
                    if (P.kh64) {
                        for (int n = 0; n < Nn; ++n) {
                            double* o = P.kh64 + 2 * ((size_t)n * plane + (size_t)j * P.n_rho + i);
                            o[0] = kr[n]; o[1] = ki[n];
                        }
                    }
                    if (P.kh32) {
                        for (int n = 0; n < Nn; ++n) {
                            float* o = P.kh32 + 2 * ((size_t)n * plane + (size_t)j * P.n_rho + i);
                            o[0] = (float)kr[n]; o[1] = (float)ki[n];
                        }
                    }
                    if (P.A) {
                        const double* a = P.A + 2 * (size_t)i * Nh;
                        for (int h = 0; h < Nh; ++h) {
                            const int n = iabs(h - P.nmax);
                            const double ar = a[2 * h], ai = a[2 * h + 1];
                            un[2 * h]     += ar * kr[n] - ai * ki[n];
                            un[2 * h + 1] += ar * ki[n] + ai * kr[n];
                        }
                    }
                }
            }
            if (P.Un) {
                double* o = P.Un + 2 * (size_t)j * Nh;
                for (int h = 0; h < 2 * Nh; ++h) o[h] = un[h];
            }
        }
        afree(buf);
    }
}

static void sincos_n(const double* x, double* s, double* c, int n) {
    double xb[S::W], sb[S::W], cb[S::W];
    for (int i = 0; i < n; i += S::W) {
        const int m = imin(S::W, n - i);
        for (int l = 0; l < S::W; ++l) xb[l] = l < m ? x[i + l] : 0.0;
        V vs, vc;
        sincos(S::loadu(xb), vs, vc);
        S::storeu(sb, vs); S::storeu(cb, vc);
        for (int l = 0; l < m; ++l) { s[i + l] = sb[l]; c[i + l] = cb[l]; }
    }
}

} // namespace PRS_ISA_NS
