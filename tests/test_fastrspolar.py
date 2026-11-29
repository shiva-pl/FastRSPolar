"""Correctness tests: run with  python tests/test_fastrspolar.py  (module dir on sys.path)."""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import fastrspolar as frp
import _fastrspolar as ext

ISAS = [i for i in ("avx512", "avx2", "scalar") if i == "scalar" or frp.info()[i]]
print("info:", frp.info(), " testing:", ISAS)

# ---------------------------------------------------------------- 1. sincos
rng = np.random.default_rng(1)
for lo, hi in [(-10, 10), (0, 1e4), (0, 1e6)]:
    x = rng.uniform(lo, hi, 200_001)
    for isa in ISAS:
        s, c = ext._sincos(x, isa)
        es, ec = np.abs(s - np.sin(x)).max(), np.abs(c - np.cos(x)).max()
        print(f"sincos {isa:7s} |x|<{max(abs(lo),hi):.0e}: max abs err sin {es:.1e} cos {ec:.1e}")
        assert es < 1e-15 * max(1, hi / 1e4) + 3e-16 and ec < 1e-15 * max(1, hi / 1e4) + 3e-16

# ---------------------------------------------- 2. against brute-force RS (2-D sum)
lam = 0.5e-6; k = 2 * np.pi / lam
a, z, Rr, coma = 0.5e-3, 10e-3, 0.2e-3, 2.0

def pupil(rho, phi):  # axicon-lens ring focus reference wave + coma
    r0 = np.sqrt((rho - Rr) ** 2 + z ** 2)
    W = coma * lam * (rho / a) ** 3 * np.cos(phi)
    return np.exp(-1j * k * (r0 + W))

def K(rho, ro, dphi):
    r = np.sqrt(rho ** 2 + ro ** 2 - 2 * rho * ro * np.cos(dphi) + z ** 2)
    return z / r ** 2 * (1 + 1j / (k * r)) * np.exp(1j * k * (r - z)) / (1j * lam)

rho, w = frp.gauss_legendre(a, 1200)
Nphi = 8192
phi = np.arange(Nphi) * 2 * np.pi / Nphi
P = pupil(rho[:, None], phi[None, :])
pts = [(Rr, 0.0), (Rr + 3e-6, 0.3), (Rr - 2e-6, np.pi), (Rr + 1e-6, 2.0), (0.5 * Rr, 1.0), (1e-6, 0.4)]
Ud = np.array([np.sum((w * rho)[:, None] * P * K(rho[:, None], ro, phi[None, :] - po)) * 2 * np.pi / Nphi
               for ro, po in pts])
ro = np.array([p[0] for p in pts]); po = np.array([p[1] for p in pts])
for isa in ISAS:
    U = frp.field(pupil, rho, w, ro, po, z, lam, nmax=40, isa=isa)
    U = U[np.arange(len(pts)), np.arange(len(pts))]
    err = np.abs(U - Ud) / np.abs(Ud).max()
    print(f"vs brute force  {isa:7s}: max rel err {err.max():.1e}   I = {np.round(np.abs(Ud)**2, 4)}")
    assert err.max() < 1e-10

# ------------------------------------------------- 3. fused == stored table + contract
ro2 = Rr + np.linspace(-20e-6, 20e-6, 37)
p, _ = frp.pupil_harmonics(pupil, rho, 30)
A = frp.pupil_weights(p, rho, w)
Un_f = ext.field_harmonics(rho, ro2, A, z, lam)
Kh = frp.kernel_table(rho, ro2, z, lam, 30)
Un_t = frp.contract(Kh, A)
e = np.abs(Un_f - Un_t).max() / np.abs(Un_f).max()
print(f"fused vs table+contract: {e:.1e}"); assert e < 1e-13
Kh32 = frp.kernel_table(rho, ro2, z, lam, 30, single=True)
e32 = np.abs(frp.contract(Kh32, A) - Un_f).max() / np.abs(Un_f).max()
print(f"complex64 table: rel err {e32:.1e}")

# ----------------------------------------------------- 4. angular sampling margin
Un2 = ext.field_harmonics(rho, ro2, A, z, lam, 2.0)
e = np.abs(Un2 - Un_f).max() / np.abs(Un_f).max()
print(f"oversample 1 vs 2: {e:.1e}"); assert e < 1e-11

# ------------------------------------------------------------ 5. rho convergence
U1 = frp.field(pupil, rho, w, ro2, [0.0], z, lam, 30)
rhob, wb = frp.gauss_legendre(a, 1800)
U2 = frp.field(pupil, rhob, wb, ro2, [0.0], z, lam, 30)
print(f"n_rho 1200 vs 1800: {np.abs(U1-U2).max()/np.abs(U2).max():.1e}  (suggest_n_rho = {frp.suggest_n_rho(a, z, lam, ro2.max())})")
print("all tests passed")
