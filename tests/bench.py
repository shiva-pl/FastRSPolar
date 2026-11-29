"""Benchmark: realistic ring focus. python tests/bench.py"""
import sys, os, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))
import fastrspolar as frp, _fastrspolar as ext

lam = 0.5e-6; k = 2*np.pi/lam
a, z, Rr, coma = 5e-3, 100e-3, 2e-3, 5.0
def pupil(rho, phi):
    return np.exp(-1j*k*(np.sqrt((rho-Rr)**2+z**2) + coma*lam*(rho/a)**3*np.cos(phi)))
ro = Rr + np.linspace(-50e-6, 50e-6, int(sys.argv[1]) if len(sys.argv) > 1 else 1000)
nr = frp.suggest_n_rho(a, z, lam, ro.max())
rho, w = frp.gauss_legendre(a, nr)
nmax = 45
p, tail = frp.pupil_harmonics(pupil, rho, nmax)
A = frp.pupil_weights(p, rho, w)
M = frp.angular_intervals(rho, ro, z, lam, nmax)
print(f"n_rho={nr}  n_ro={ro.size}  nmax={nmax} (tail {tail:.0e})  mean M={M.mean():.0f} max M={M.max()}  threads={frp.info()['openmp_threads']}")

res = {}
for isa in [i for i in ("avx512", "avx2") if frp.info()[i]] + ["scalar"]:
    sub = ro if isa != "scalar" else ro[:ro.size//10]
    t = time.perf_counter(); Un = ext.field_harmonics(rho, sub, A, z, lam, isa=isa); dt = time.perf_counter()-t
    if isa == "scalar": dt *= 10
    res[isa] = Un if isa != "scalar" else None
    print(f"{isa:7s}: {dt:7.2f} s for the whole (ro, phi_o) plane")
t = time.perf_counter(); ext.field_harmonics(rho, ro, A[:, nmax:nmax+1], z, lam); t0 = time.perf_counter()-t
samples = 2*(M+1).sum()            # full-circle samples a direct 2-D sum needs per azimuth
print(f"kernel-sample cost only (nmax=0): {t0:.2f} s -> {t0/((M+1).sum())*1e9:.2f} ns/sample (all threads)")
print(f"direct 2-D sum with the SAME SIMD sincos, 360 azimuths: ~{t0*2*360:.0f} s   (1 azimuth: ~{t0*2:.1f} s)")
t = time.perf_counter(); Kh = frp.kernel_table(rho, ro, z, lam, nmax, single=True); tk = time.perf_counter()-t
t = time.perf_counter(); Un_t = frp.contract(Kh, A); tc = time.perf_counter()-t
print(f"stored table (complex64, {Kh.nbytes/1e9:.2f} GB): build {tk:.2f} s, then per new pupil {tc*1e3:.0f} ms (numpy contract)")
U = frp.synthesize(res['avx512'] if 'avx512' in res else res['avx2'], np.linspace(0, 2*np.pi, 360, endpoint=False))
I = np.abs(U)**2
print(f"ring: peak I at ro-R = {(ro[np.argmax(I.max(1))]-Rr)*1e6:.1f} um; azimuthal max/min of peak row = {I.max(1).max()/I[np.argmax(I.max(1))].min():.2f}")
