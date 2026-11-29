// Shared, ISA-independent definitions. Plain C-style data only, so that the
// ISA-specific translation units never instantiate shared inline/template code
// (which the linker could otherwise fold into an AVX-512 copy used everywhere).
#pragma once
#include <cstdint>

namespace prs {

// Angular sampling table for one value of M (half-circle intervals).
//   Delta-phi_q = q*pi/M,  q = 0..M  (rows q > M up to Q-1 are zero padding)
//   s2[q]       = sin^2(Delta-phi_q / 2)
//   T[q*NnPad + n] = w_q * cos(n * Delta-phi_q),   w_q = (2*pi/M) * (1/2 at q=0,M)
// so that  sum_q T[q,n] * K(Delta-phi_q) = \oint K(dphi) cos(n dphi) d(dphi)
// (trapezoid rule on the full circle, using evenness of K).
struct TableView {
    int M;
    int Q;               // padded row count (multiple of 8)
    const double* s2;    // [Q]
    const double* T;     // [Q * NnPad]
};

struct Problem {
    // geometry / physics
    const double* rho; int n_rho;     // pupil radial nodes
    const double* ro;  int n_ro;      // observation radii
    double z;                         // pupil-to-observation distance
    double k;                         // wave number 2*pi/lambda
    double lam;                       // wavelength
    int    inv_kr;                    // 1: keep the (1 + i/(kr)) factor, 0: drop 1/(kr)
    // harmonics
    int nmax;                         // harmonics 0..nmax of the kernel
    int NnPad;                        // nmax+1 rounded up to a multiple of 8
    // tables: pair_tab[j * n_pairs + p] -> index into tables[]
    const TableView* tables;
    const int32_t*   pair_tab;
    int n_pairs;                      // ceil(n_rho / 2)
    int Qmax;
    int n_threads;                    // <= 0: OpenMP default
    // outputs (any may be null)
    double* kh64;   // complex128 [nmax+1][n_ro][n_rho], interleaved re/im
    float*  kh32;   // complex64, same layout
    const double* A;  // complex128 [n_rho][2*nmax+1] pupil weights (w_i rho_i p_n(rho_i))
    double* Un;       // complex128 [n_ro][2*nmax+1]
};

void run_avx512(const Problem& P);
void run_avx2(const Problem& P);
void run_scalar(const Problem& P);

// Test hooks: vectorised sincos on n values (n need not be a multiple of W).
void sincos_avx512(const double* x, double* s, double* c, int n);
void sincos_avx2(const double* x, double* s, double* c, int n);
void sincos_scalar(const double* x, double* s, double* c, int n);

} // namespace prs
