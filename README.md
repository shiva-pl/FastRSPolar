# FastRSPolar — fast exact Rayleigh–Sommerfeld for rotationally symmetric systems

Computes the scalar RS field (first kind, **exact kernel including the 1/(kr) term**,
no Fresnel/Fraunhofer/Debye approximation) on a polar observation grid (ro, φo) at
distance z from a planar pupil. Built for focal regions far off-axis (axicon ring
foci), where Fourier-type methods fail.

## Method

The RS kernel depends on the two azimuths only through Δφ = φ − φo, so the φ-integral is a
circular convolution and becomes diagonal in angular harmonics:

    U(ro, φo) = Σn e^{inφo} Σi wi ρi pn(ρi) Kh|n|(ρi, ro)
    pn(ρ)     = (1/2π) ∮ P(ρ, φ) e^{-inφ} dφ           ← Python (np.fft), coarse φ grid
    Khn       = ∮ K(ρ, ro, Δφ) cos(nΔφ) dΔφ            ← C++ (fine Δφ grid, SIMD, OpenMP)
    K         = z/(iλr²) (1 + i/(kr)) e^{ik(r−z)},  r² = (ρ−ro)² + 4ρ ro sin²(Δφ/2) + z²

* The rotationally symmetric axicon/lens phase only feeds n = 0; aberrations set
  nmax ≈ 2π·(aberration amplitude in waves) + ~10 (the helper warns if too small).
* The kernel needs a fine angular grid (its phase swings by ~kρro/z), the pupil doesn't:
  the two samplings are decoupled. The kernel is even, so only [0, π] is sampled.
* Angular sampling is chosen per (ρ, ro): 2M ≥ B + 10·B^{1/3} + nmax + 32, B = kρro/r_min,
  which puts aliasing below ~1e-12 (`oversample` scales it). The trapezoid rule on a
  periodic integrand converges exponentially, so this is exact to rounding.
* ρ: Gauss–Legendre. It must resolve the *non-stationary* part of the kernel (light
  that does not reach the observation point), ~k·a(a+ro)/z rad across the pupil, or that
  part aliases. `suggest_n_rho()` gives a start; confirm by +30–50 %.
* Phases are evaluated cancellation-free (r − z = s/(r+z)) in double precision.
  The constant factor e^{−ikz} relative to the textbook kernel cancels in |U|².

## Build

Requires a C++17 compiler with OpenMP, CMake ≥ 3.18, Python with numpy and pybind11
(`pip install pybind11 numpy`; if pybind11 is not installed, CMake fetches v2.13.6).

**Windows (MSVC, Visual Studio 2019/2022):**

    cmake -S . -B build -A x64
    cmake --build build --config Release

**Linux / MinGW / macOS-x86:**

    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
    cmake --build build -j

The build copies the library into `python/`, next to `fastrspolar.py`. To use it, put that
folder on the path (`export PYTHONPATH=/path/to/FastRSPolar/python`, or `sys.path.insert`),
then `import fastrspolar`. If the library isn't next to `fastrspolar.py`, the loader also looks
in `../build`, `../build/Release` and `$FASTRSPOLAR_PATH`.

**The library only loads in the Python it was built for.** Its file name carries the ABI
tag (`_fastrspolar.cpython-312-x86_64-linux-gnu.so` = CPython 3.12). CMake builds for, in
this order: `-DPython_EXECUTABLE=...` if given, else the active conda env / venv
(`$CONDA_PREFIX`, `$VIRTUAL_ENV`), else the first `python3` on PATH. So activate your env
before configuring, or pass the interpreter explicitly:

    conda activate general
    cmake -S . -B build                       # picks $CONDA_PREFIX/bin/python
    cmake -S . -B build -DPython_EXECUTABLE=$(which python)   # or explicitly

Configure prints `FastRSPolar: building for Python X.Y (...), module suffix ...` and stops
with an error if that suffix would not be importable by the chosen interpreter.
Switching interpreters in an existing build directory is handled (cached Python results
are cleared); deleting `build/` also always works.

One binary contains AVX-512, AVX2+FMA and scalar engines, each compiled with its own
flags; the fastest one the CPU supports is picked at run time (cpuid/xgetbv), so the
.pyd is safe to copy to other machines. Override with `isa="avx2"` etc. or the
environment variable `FASTRSPOLAR_ISA`. LTO/LTCG is disabled on purpose (it could merge
AVX-512 code into the generic paths). Do not add `/fp:fast` or `-ffast-math`.

## Usage

```python
import numpy as np
import fastrspolar as frp                   # python/fastrspolar.py + _fastrspolar.pyd

lam = 0.5e-6; k = 2*np.pi/lam
a, z, R = 5e-3, 100e-3, 2e-3                # pupil radius, distance, ring radius

def pupil(rho, phi):                        # E0 = A exp(ikΦ), Φ = -(r0 + OPD)
    r0  = np.sqrt((rho - R)**2 + z**2)      # ring-focus reference wave
    opd = 5*lam*(rho/a)**3*np.cos(phi)      # 5 waves of coma
    return np.exp(-1j*k*(r0 + opd))

ro  = R + np.linspace(-50e-6, 50e-6, 1000)
phi = np.linspace(0, 2*np.pi, 720, endpoint=False)
rho, w = frp.gauss_legendre(a, frp.suggest_n_rho(a, z, lam, ro.max()))

U = frp.field(pupil, rho, w, ro, phi, z, lam, nmax=45)     # (1000, 720) complex
I = np.abs(U)**2
```

Many pupils, same geometry (aberration sweeps, tolerancing): build the kernel table once.

```python
Kh = frp.kernel_table(rho, ro, z, lam, nmax=45, single=True)   # (46, n_ro, n_rho)
for opd_case in cases:
    U = frp.field(make_pupil(opd_case), rho, w, ro, phi, z, lam, 45, kernel=Kh)
```

`single=True` halves memory; the contraction then runs in complex64 (~3e-7 relative).

### API

| Function | Purpose |
|---|---|
| `field(pupil, rho, w, ro, phi_o, z, wavelength, nmax, ...)` | Complete field U(ro, φo) |
| `kernel_table(rho, ro, z, wavelength, nmax, single=False)` | Store Kh[n, j, i] for reuse |
| `pupil_harmonics(pupil, rho, nmax, nphi=None)` | pn(ρi) and the truncated tail |
| `pupil_weights(p, rho, w)` | A = w·ρ·p, input of the fused C++ call |
| `contract(Kh, A)` / `synthesize(Un, phi_o)` | Table × pupil, harmonics → azimuths |
| `_fastrspolar.field_harmonics(rho, ro, A, z, wavelength, ...)` | Fused C++: Un[j, n], no table stored |
| `angular_intervals(...)` | M used per (ro, ρ) (cost diagnostics) |
| `info()` | CPU features, selected ISA, thread count |

Common keyword arguments: `oversample` (angular safety factor, default 1),
`include_inv_kr` (keep the 1/(kr) term, default True), `isa`, `threads` (0 = all).
The GIL is released during the C++ work.

## Performance (measured, 2-core Xeon @ 2.1 GHz with AVX-512)

a = 5 mm, z = 100 mm, ring radius 2 mm, λ = 0.5 µm, 5 waves coma, nmax = 45,
2920 GL nodes in ρ, 1000 radii across ±50 µm, any number of azimuths:

| | Time |
|---|---|
| AVX-512 engine, whole plane | 4.3 s |
| AVX2 engine | 7.1 s |
| scalar engine | 41 s |
| direct 2-D sum, same SIMD sincos, 360 azimuths | ~1600 s (estimated from sample cost) |
| kernel table build (1.07 GB, complex64) | 4.2 s |
| each further pupil with stored table | 0.12 s |

Cost scales as n_ro × Σρ M (kernel samples) × (1 + ~nmax/16) and linearly with cores;
the number of azimuths is free.

## Tests

    python tests/test_fastrspolar.py   # sincos accuracy, vs brute-force RS (~6e-13), ISA agreement, convergence
    python tests/bench.py [n_ro]

## Limits

Requires coaxial geometry: planar pupil at z = 0 and observation plane at z, both
perpendicular to the axis. Anything non-symmetric (decentre, tilt, aberrations) must be
expressible in the pupil field P(ρ, φ); a tilted observation plane breaks the method.
For a z-scan, call once per z (pupil harmonics can be reused).

## License

MIT — see [LICENSE](LICENSE).
