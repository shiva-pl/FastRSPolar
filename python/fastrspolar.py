r"""Polar angular-harmonic Rayleigh-Sommerfeld propagation (Python side).

The pupil field P(rho, phi) and its aberrations live in Python; the C++ extension
(_fastrspolar) only evaluates the rotationally invariant RS kernel and projects it
onto angular harmonics -- the part that costs sincos on a fine angular grid.

    U(ro, phi_o) = sum_n exp(i n phi_o) sum_i w_i rho_i p_n(rho_i) Kh_|n|(rho_i, ro)

    p_n(rho)   = (1/2pi) \oint P(rho, phi) exp(-i n phi) dphi        (pupil harmonics)
    Kh_n       = \oint K(rho, ro, dphi) cos(n dphi) d(dphi)          (from C++)
    K          = z/(i lam r^2) (1 + i/(k r)) exp(i k (r - z))       (exact RS, first kind)

Valid for a planar, rotationally symmetric geometry (pupil plane parallel to the
observation plane, coaxial). Anything not rotationally symmetric belongs in P.
"""
from __future__ import annotations

import numpy as np


def _load_extension():
    """Import _fastrspolar from sys.path, $FASTRSPOLAR_PATH, next to this file, or ../build.

    Gives an actionable error if the library exists but was built for another Python.
    """
    import glob, importlib, importlib.machinery, importlib.util, os, sys
    try:
        return importlib.import_module("_fastrspolar")
    except ModuleNotFoundError as e:
        if e.name != "_fastrspolar":
            raise
        first = e
    # (any other ImportError -- e.g. a missing libgomp -- propagates with its own message)
    here = os.path.dirname(os.path.abspath(__file__))
    dirs = [d for d in os.environ.get("FASTRSPOLAR_PATH", "").split(os.pathsep) if d]
    dirs += [here, os.path.join(here, "..", "build"), os.path.join(here, "..", "build", "Release")]
    found = []
    for d in dirs:
        found += [f for f in sorted(glob.glob(os.path.join(d, "_fastrspolar*")))
                  if f.endswith((".so", ".pyd")) and f not in found]
    suffixes = importlib.machinery.EXTENSION_SUFFIXES
    # accept the exact ABI tag (e.g. .cpython-312-x86_64-linux-gnu.so) or an untagged name;
    # a library tagged for another interpreter must not be loaded (crash / undefined symbols)
    untagged = {"_fastrspolar.so", "_fastrspolar.pyd"}
    usable = [f for f in found if f.endswith(suffixes[0]) or os.path.basename(f) in untagged]
    if usable:
        spec = importlib.util.spec_from_file_location("_fastrspolar", usable[0])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["_fastrspolar"] = mod
        spec.loader.exec_module(mod)
        return mod
    py = f"{sys.version_info.major}.{sys.version_info.minor}"
    if found:
        raise ImportError(
            f"Found {', '.join(os.path.basename(f) for f in found)}, but this interpreter "
            f"({sys.executable}, Python {py}) only loads extensions ending in {suffixes[0]!r}: "
            f"the library was built for a different Python. Rebuild with\n"
            f"    cmake -S . -B build -DPython_EXECUTABLE={sys.executable}\n"
            f"    cmake --build build -j") from first
    raise ImportError(
        "Cannot find the compiled _fastrspolar library. Searched sys.path and:\n    "
        + "\n    ".join(os.path.abspath(d) for d in dirs)
        + "\nBuild it (see README) or set FASTRSPOLAR_PATH to the directory holding _fastrspolar*.so") from first


_ext = _load_extension()

info = _ext.info
angular_intervals = _ext.angular_intervals


def gauss_legendre(a: float, n: int, panels: int = 1, a0: float = 0.0):
    """Composite Gauss-Legendre nodes/weights on [a0, a] with `panels` equal panels of n nodes."""
    x, w = np.polynomial.legendre.leggauss(n)
    edges = np.linspace(a0, a, panels + 1)
    h = np.diff(edges) / 2
    rho = (edges[:-1, None] + h[:, None] * (x[None, :] + 1)).ravel()
    wts = (h[:, None] * w[None, :]).ravel()
    return rho, wts


def suggest_n_rho(a: float, z: float, wavelength: float, ro_max: float, margin: float = 1.3) -> int:
    """Rough GL node count over [0, a]: ~pi nodes per 2pi of the fastest (non-stationary) term.

    That term has phase ~ k * a * (a + ro_max) / z across the pupil. Always confirm by
    increasing n_rho ~30-50 % and checking the change.
    """
    k = 2 * np.pi / wavelength
    phase = k * a * (a + ro_max) / z
    return int(np.ceil(margin * phase / 2 + 40))


def pupil_harmonics(pupil, rho: np.ndarray, nmax: int, nphi: int | None = None):
    """Angular harmonics p_n(rho_i), n = -nmax..nmax, of a pupil field.

    pupil(rho[:, None], phi[None, :]) -> complex array (n_rho, nphi).
    Returns (p, tail) where p has shape (n_rho, 2*nmax+1) and `tail` is the largest
    |p_n| outside |n| <= nmax relative to max |p|: if it is not small, raise nmax.
    """
    if nphi is None:
        nphi = 1 << int(np.ceil(np.log2(8 * (2 * nmax + 1))))
    if nphi < 2 * (2 * nmax + 1):
        raise ValueError("nphi must be >= 2*(2*nmax+1)")
    phi = np.arange(nphi) * (2 * np.pi / nphi)
    P = np.asarray(pupil(rho[:, None], phi[None, :]), dtype=complex)
    if P.shape != (rho.size, nphi):
        P = np.broadcast_to(P, (rho.size, nphi))
    F = np.fft.fft(P, axis=1) / nphi
    n = np.arange(-nmax, nmax + 1)
    p = F[:, n % nphi]
    mask = np.ones(nphi, bool)
    mask[n % nphi] = False
    scale = np.abs(F).max()
    tail = np.abs(F[:, mask]).max() / scale if mask.any() and scale > 0 else 0.0
    return p, tail


def pupil_weights(p: np.ndarray, rho: np.ndarray, w: np.ndarray) -> np.ndarray:
    """A[i, h] = w_i * rho_i * p_h(rho_i): the input of field_harmonics()."""
    return np.ascontiguousarray((w * rho)[:, None] * p)


def contract(Kh: np.ndarray, A: np.ndarray) -> np.ndarray:
    """Un[j, h] = sum_i Kh[|n_h|, j, i] * A[i, h] using a stored kernel table (BLAS matvecs)."""
    nmax = (A.shape[1] - 1) // 2
    if Kh.shape[0] < nmax + 1:
        raise ValueError("kernel table has fewer harmonics than A needs")
    Un = np.empty((Kh.shape[1], A.shape[1]), dtype=np.result_type(Kh, A))
    Ac = A.astype(Kh.dtype, copy=False)          # keep BLAS in the table's precision (no 1 GB upcasts)
    for n in range(nmax + 1):
        cols = [nmax + n] if n == 0 else [nmax + n, nmax - n]   # +n and -n share Kh[n]
        Un[:, cols] = Kh[n] @ Ac[:, cols]
    return Un


def synthesize(Un: np.ndarray, phi_o) -> np.ndarray:
    """U[j, m] = sum_h Un[j, h] exp(i n_h phi_o[m]) for arbitrary azimuths phi_o."""
    nmax = (Un.shape[1] - 1) // 2
    n = np.arange(-nmax, nmax + 1)
    phi_o = np.atleast_1d(np.asarray(phi_o, dtype=float))
    return Un @ np.exp(1j * n[:, None] * phi_o[None, :])


def field(pupil, rho, w, ro, phi_o, z, wavelength, nmax, *, oversample=1.0,
          include_inv_kr=True, nphi=None, kernel=None, isa="auto", threads=0,
          tail_warn=1e-8):
    """Complex field U(ro_j, phi_o_m), shape (len(ro), len(phi_o)).

    kernel: optional precomputed table from kernel_table() (same rho, ro, z, wavelength
    and >= nmax harmonics) to reuse across many pupils; otherwise the fused C++ path
    is used (no kernel storage).
    """
    rho = np.ascontiguousarray(rho, dtype=float)
    ro = np.ascontiguousarray(ro, dtype=float)
    p, tail = pupil_harmonics(pupil, rho, nmax, nphi)
    if tail > tail_warn:
        import warnings
        warnings.warn(f"pupil harmonics beyond nmax={nmax} reach {tail:.1e} of the peak; increase nmax")
    A = pupil_weights(p, rho, np.asarray(w, dtype=float))
    if kernel is None:
        Un = _ext.field_harmonics(rho, ro, A, z, wavelength, oversample, include_inv_kr, isa, threads)
    else:
        Un = contract(kernel, A)
    return synthesize(Un, phi_o)


def kernel_table(rho, ro, z, wavelength, nmax, *, oversample=1.0, include_inv_kr=True,
                 single=False, isa="auto", threads=0):
    """Kh[n, j, i], n = 0..nmax. Memory: (nmax+1)*len(ro)*len(rho)*16 bytes (8 if single)."""
    return _ext.kernel_harmonics(np.ascontiguousarray(rho, float), np.ascontiguousarray(ro, float),
                                 z, wavelength, nmax, oversample, include_inv_kr, single, isa, threads)
