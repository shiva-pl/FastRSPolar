// pybind11 front end: argument checking, angular-sampling tables, ISA dispatch.
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <pybind11/complex.h>
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif
#include "common.hpp"

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <intrin.h>
#include <immintrin.h>
#endif

namespace py = pybind11;
using cplx = std::complex<double>;
using darr = py::array_t<double, py::array::c_style | py::array::forcecast>;
using carr = py::array_t<cplx, py::array::c_style | py::array::forcecast>;

static const double PI = 3.14159265358979323846;

// ----------------------------------------------------------------- CPU detection
static bool cpu_avx512() {
#if !defined(PRS_HAVE_AVX512)
    return false;
#elif defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    if (!((r[2] >> 27) & 1)) return false;                    // OSXSAVE
    if ((_xgetbv(0) & 0xE6) != 0xE6) return false;            // XMM|YMM|opmask|ZMM state enabled by OS
    __cpuidex(r, 7, 0);
    return (r[1] >> 16) & 1;                                  // AVX512F
#elif defined(__GNUC__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f");
#else
    return false;
#endif
}
static bool cpu_avx2() {
#if !defined(PRS_HAVE_AVX2)
    return false;
#elif defined(_MSC_VER)
    int r[4];
    __cpuid(r, 0);
    if (r[0] < 7) return false;
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1;
    if (!((r[2] >> 27) & 1) || !fma) return false;
    if ((_xgetbv(0) & 0x6) != 0x6) return false;
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;                                   // AVX2
#elif defined(__GNUC__)
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}

static std::string pick_isa(std::string req) {
    if (req == "auto") {
        if (const char* e = std::getenv("FASTRSPOLAR_ISA")) req = e;
    }
    const bool a5 = cpu_avx512(), a2 = cpu_avx2();
    if (req == "auto") return a5 ? "avx512" : (a2 ? "avx2" : "scalar");
    if (req == "avx512" && !a5) throw std::invalid_argument("AVX-512 not available on this CPU/build");
    if (req == "avx2" && !a2) throw std::invalid_argument("AVX2+FMA not available on this CPU/build");
    if (req != "avx512" && req != "avx2" && req != "scalar")
        throw std::invalid_argument("isa must be 'auto', 'avx512', 'avx2' or 'scalar'");
    return req;
}

static void dispatch(const std::string& isa, const prs::Problem& P) {
#ifdef PRS_HAVE_AVX512
    if (isa == "avx512") { prs::run_avx512(P); return; }
#endif
#ifdef PRS_HAVE_AVX2
    if (isa == "avx2") { prs::run_avx2(P); return; }
#endif
    prs::run_scalar(P);
}

// ------------------------------------------------------- angular sampling tables
// Kernel phase k*r(dphi) has instantaneous angular frequency <= B = k rho ro / r_min.
// Its Fourier coefficients decay like J_m(B) beyond m ~ B (Airy-type tail, width
// ~B^(1/3)); the trapezoid rule with 2M points aliases harmonic 2M-n onto n, so
// we need 2M - nmax > B + c B^(1/3).  c = 10 gives ~1e-12 relative.
static int quantize_M(int M) {
    M = std::max(M, 32);
    int p = 1;
    while (p * 2 <= M) p *= 2;
    const int step = std::max(16, p / 8);          // <= ~12% oversize, few distinct tables
    return ((M + step - 1) / step) * step;
}
static int m_needed(double rho, double ro, double z, double k, int nmax, double oversample) {
    const double d = rho - ro;
    const double B = k * rho * ro / std::sqrt(z * z + d * d);
    const double nfull = oversample * (B + 10.0 * std::cbrt(B)) + nmax + 32.0;
    return quantize_M((int)std::ceil(0.5 * nfull));
}

struct Prepared {
    std::vector<std::vector<double>> s2, T;
    std::vector<prs::TableView> views;
    std::vector<int32_t> pair_tab;
    int n_pairs = 0, Qmax = 0, NnPad = 0;
};

static Prepared prepare(const double* rho, int n_rho, const double* ro, int n_ro,
                        double z, double k, int nmax, double oversample) {
    Prepared S;
    S.NnPad = ((nmax + 1 + 7) / 8) * 8;
    S.n_pairs = (n_rho + 1) / 2;
    S.pair_tab.resize((size_t)n_ro * S.n_pairs);
    std::map<int, int> idx;
    std::vector<int> Ms;
    for (int j = 0; j < n_ro; ++j)
        for (int p = 0; p < S.n_pairs; ++p) {
            const int ia = 2 * p, ib = std::min(2 * p + 1, n_rho - 1);
            const int M = std::max(m_needed(rho[ia], ro[j], z, k, nmax, oversample),
                                   m_needed(rho[ib], ro[j], z, k, nmax, oversample));
            auto it = idx.find(M);
            if (it == idx.end()) { it = idx.emplace(M, (int)Ms.size()).first; Ms.push_back(M); }
            S.pair_tab[(size_t)j * S.n_pairs + p] = it->second;
        }
    const int nt = (int)Ms.size();
    S.s2.resize(nt); S.T.resize(nt); S.views.resize(nt);
#pragma omp parallel for schedule(dynamic, 1)
    for (int t = 0; t < nt; ++t) {
        const int M = Ms[t];
        const int Q = ((M + 1 + 7) / 8) * 8;
        std::vector<double>& s2 = S.s2[t];
        std::vector<double>& T = S.T[t];
        s2.assign(Q, 0.0);
        T.assign((size_t)Q * S.NnPad, 0.0);
        for (int q = 0; q <= M; ++q) {
            const double h = std::sin(0.5 * PI * q / M);
            s2[q] = h * h;
            const double w = (2.0 * PI / M) * ((q == 0 || q == M) ? 0.5 : 1.0);
            for (int n = 0; n <= nmax; ++n) {
                const long long m = ((long long)n * q) % (2LL * M);   // exact argument reduction
                T[(size_t)q * S.NnPad + n] = w * std::cos(PI * (double)m / M);
            }
        }
    }
    for (int t = 0; t < nt; ++t) {
        const int Q = (int)S.s2[t].size();
        S.views[t] = prs::TableView{Ms[t], Q, S.s2[t].data(), S.T[t].data()};
        S.Qmax = std::max(S.Qmax, Q);
    }
    return S;
}

static void check_common(const darr& rho, const darr& ro, double z, double wavelength, double oversample) {
    if (rho.ndim() != 1 || ro.ndim() != 1) throw std::invalid_argument("rho and ro must be 1-D");
    if (rho.size() < 1 || ro.size() < 1) throw std::invalid_argument("rho and ro must be non-empty");
    if (!(z > 0) || !(wavelength > 0)) throw std::invalid_argument("z and wavelength must be > 0");
    if (!(oversample >= 0.5)) throw std::invalid_argument("oversample must be >= 0.5");
    for (py::ssize_t i = 0; i < rho.size(); ++i)
        if (!(rho.data()[i] >= 0)) throw std::invalid_argument("rho must be >= 0");
    for (py::ssize_t i = 0; i < ro.size(); ++i)
        if (!(ro.data()[i] >= 0)) throw std::invalid_argument("ro must be >= 0");
}

static prs::Problem make_problem(const darr& rho, const darr& ro, double z, double wavelength,
                                 int nmax, bool inv_kr, int threads, const Prepared& S) {
    prs::Problem P{};
    P.rho = rho.data(); P.n_rho = (int)rho.size();
    P.ro = ro.data();   P.n_ro = (int)ro.size();
    P.z = z; P.lam = wavelength; P.k = 2.0 * PI / wavelength;
    P.inv_kr = inv_kr ? 1 : 0;
    P.nmax = nmax; P.NnPad = S.NnPad;
    P.tables = S.views.data(); P.pair_tab = S.pair_tab.data();
    P.n_pairs = S.n_pairs; P.Qmax = S.Qmax;
    P.n_threads = threads;
    return P;
}

// ------------------------------------------------------------------ bindings
static py::array kernel_harmonics(darr rho, darr ro, double z, double wavelength, int nmax,
                                  double oversample, bool include_inv_kr, bool single,
                                  std::string isa, int threads) {
    check_common(rho, ro, z, wavelength, oversample);
    if (nmax < 0) throw std::invalid_argument("nmax must be >= 0");
    const std::string use = pick_isa(isa);
    const py::ssize_t nr = rho.size(), no = ro.size();
    py::array out = single ? py::array(py::array_t<std::complex<float>>({(py::ssize_t)nmax + 1, no, nr}))
                           : py::array(py::array_t<cplx>({(py::ssize_t)nmax + 1, no, nr}));
    const double k = 2.0 * PI / wavelength;
    {
        py::gil_scoped_release nogil;
        Prepared S = prepare(rho.data(), (int)nr, ro.data(), (int)no, z, k, nmax, oversample);
        prs::Problem P = make_problem(rho, ro, z, wavelength, nmax, include_inv_kr, threads, S);
        if (single) P.kh32 = static_cast<float*>(out.mutable_data());
        else P.kh64 = static_cast<double*>(out.mutable_data());
        dispatch(use, P);
    }
    return out;
}

static carr field_harmonics(darr rho, darr ro, carr A, double z, double wavelength,
                            double oversample, bool include_inv_kr, std::string isa, int threads) {
    check_common(rho, ro, z, wavelength, oversample);
    if (A.ndim() != 2 || A.shape(0) != rho.size() || A.shape(1) % 2 != 1)
        throw std::invalid_argument("A must have shape (len(rho), 2*nmax+1)");
    const int nmax = (int)(A.shape(1) - 1) / 2;
    const std::string use = pick_isa(isa);
    const py::ssize_t no = ro.size();
    carr Un({no, (py::ssize_t)(2 * nmax + 1)});
    const double k = 2.0 * PI / wavelength;
    {
        py::gil_scoped_release nogil;
        Prepared S = prepare(rho.data(), (int)rho.size(), ro.data(), (int)no, z, k, nmax, oversample);
        prs::Problem P = make_problem(rho, ro, z, wavelength, nmax, include_inv_kr, threads, S);
        P.A = reinterpret_cast<const double*>(A.data());
        P.Un = reinterpret_cast<double*>(Un.mutable_data());
        dispatch(use, P);
    }
    return Un;
}

static py::array_t<int32_t> angular_intervals(darr rho, darr ro, double z, double wavelength,
                                               int nmax, double oversample) {
    check_common(rho, ro, z, wavelength, oversample);
    const double k = 2.0 * PI / wavelength;
    const py::ssize_t nr = rho.size(), no = ro.size();
    py::array_t<int32_t> out({no, nr});
    int32_t* o = out.mutable_data();
    for (py::ssize_t j = 0; j < no; ++j)
        for (py::ssize_t i = 0; i < nr; ++i)
            o[j * nr + i] = m_needed(rho.data()[i], ro.data()[j], z, k, nmax, oversample);
    return out;
}

static py::tuple sincos_test(darr x, std::string isa) {
    const std::string use = pick_isa(isa);
    py::array_t<double> s(x.size()), c(x.size());
    const int n = (int)x.size();
#ifdef PRS_HAVE_AVX512
    if (use == "avx512") { prs::sincos_avx512(x.data(), s.mutable_data(), c.mutable_data(), n); return py::make_tuple(s, c); }
#endif
#ifdef PRS_HAVE_AVX2
    if (use == "avx2") { prs::sincos_avx2(x.data(), s.mutable_data(), c.mutable_data(), n); return py::make_tuple(s, c); }
#endif
    prs::sincos_scalar(x.data(), s.mutable_data(), c.mutable_data(), n);
    return py::make_tuple(s, c);
}

static py::dict info() {
    py::dict d;
    d["avx512"] = cpu_avx512();
    d["avx2"] = cpu_avx2();
    d["default_isa"] = pick_isa("auto");
#ifdef _OPENMP
    d["openmp_threads"] = omp_get_max_threads();
#else
    d["openmp_threads"] = 1;
#endif
    return d;
}

PYBIND11_MODULE(_fastrspolar, m) {
    m.doc() = "Angular-harmonic (polar) evaluation of the Rayleigh-Sommerfeld integral";
    m.def("kernel_harmonics", &kernel_harmonics,
          py::arg("rho"), py::arg("ro"), py::arg("z"), py::arg("wavelength"), py::arg("nmax"),
          py::arg("oversample") = 1.0, py::arg("include_inv_kr") = true, py::arg("single") = false,
          py::arg("isa") = "auto", py::arg("threads") = 0,
          R"doc(Kernel harmonics Kh[n, j, i] = \oint K(rho_i, ro_j, dphi) cos(n dphi) d(dphi), n = 0..nmax.

K = z / (i lambda r^2) * (1 + i/(k r)) * exp(i k (r - z)),
r^2 = rho^2 + ro^2 - 2 rho ro cos(dphi) + z^2.
Note the constant phase exp(-i k z) relative to the textbook RS kernel.
Returns complex128 (or complex64 if single=True) array of shape (nmax+1, len(ro), len(rho)).)doc");
    m.def("field_harmonics", &field_harmonics,
          py::arg("rho"), py::arg("ro"), py::arg("A"), py::arg("z"), py::arg("wavelength"),
          py::arg("oversample") = 1.0, py::arg("include_inv_kr") = true,
          py::arg("isa") = "auto", py::arg("threads") = 0,
          R"doc(Fused version: Un[j, h] = sum_i A[i, h] * Kh[|h - nmax|, j, i], h = 0..2*nmax.

A[i, h] = w_i * rho_i * p_{h-nmax}(rho_i): quadrature weight times rho times the pupil
angular harmonic. The field is U(ro_j, phi_o) = sum_h Un[j, h] exp(i (h - nmax) phi_o).
Memory-light: the kernel table is never stored.)doc");
    m.def("angular_intervals", &angular_intervals,
          py::arg("rho"), py::arg("ro"), py::arg("z"), py::arg("wavelength"), py::arg("nmax"),
          py::arg("oversample") = 1.0,
          "Half-circle interval count M used for each (ro_j, rho_i); kernel cost ~ sum of M.");
    m.def("info", &info, "CPU features and the ISA that 'auto' selects.");
    m.def("_sincos", &sincos_test, py::arg("x"), py::arg("isa") = "auto", "Test hook for the SIMD sincos.");
}
