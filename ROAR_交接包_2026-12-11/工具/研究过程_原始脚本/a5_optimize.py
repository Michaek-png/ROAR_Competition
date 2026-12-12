"""Re-optimise the racing line for lap time under the telemetry-calibrated drag-aware model.

Path = current raceline + n(s) * left_normal(s), n is a periodic cubic spline of knot offsets,
bounded by the wall clearances stored in the submission (same margin as the current line).
usage: a5_optimize.py base.npz modelfit.npz <dir of phys.py> out.npz [ay_lim] [a_brk_turn] [knot_pts] [margin] [iters]
"""
import sys
import time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

sys.path.insert(0, sys.argv[3])
import phys

base = np.load(sys.argv[1])
fit = np.load(sys.argv[2])
OUT = sys.argv[4]
AY_LIM = float(sys.argv[5]) if len(sys.argv) > 5 else 26.0
A_BRK = float(sys.argv[6]) if len(sys.argv) > 6 else 16.9
KNOT_PTS = float(sys.argv[7]) if len(sys.argv) > 7 else 10.0
MARGIN = float(sys.argv[8]) if len(sys.argv) > 8 else 0.24
ITERS = int(sys.argv[9]) if len(sys.argv) > 9 else 150
WARM = sys.argv[10] if len(sys.argv) > 10 else None

r, l_clr, r_clr = base["r"], base["l_clr"], base["r_clr"]
M = len(r)
drag = phys.Drag(float(fit["k2"]), float(fit["k4"]))
seg = np.roll(r, -1, axis=0) - r
ds0 = np.linalg.norm(seg, axis=1)
tang = seg / ds0[:, None]
# centred normal (average of adjacent segment directions) for a smoother offset direction
tc = tang + np.roll(tang, 1, axis=0)
tc /= np.linalg.norm(tc, axis=1)[:, None]
nrm = np.column_stack([-tc[:, 1], tc[:, 0]])
s_ref = np.arange(M) * 2.0
L = M * 2.0

hi = l_clr - MARGIN
lo = -(r_clr - MARGIN)
# the current line itself must be feasible
hi = np.maximum(hi, 0.0)
lo = np.minimum(lo, 0.0)

nk = int(round(M / KNOT_PTS))
s_k = np.arange(nk) * (L / nk)
W = np.zeros((M, nk))
for j in range(nk):
    e = np.zeros(nk + 1)
    e[j] = 1.0
    if j == 0:
        e[-1] = 1.0
    cs = CubicSpline(np.append(s_k, L), e, bc_type="periodic")
    W[:, j] = cs(s_ref)
print(f"M={M} knots={nk} (every {L/nk:.1f} m)  ay_lim={AY_LIM} a_brk={A_BRK} margin={MARGIN}", flush=True)


def paths(A):
    """A: (B, nk) -> (B, M, 2)"""
    n = A @ W.T
    return r[None] + n[..., None] * nrm[None], n


def smooth_k(k):
    return 0.25 * np.roll(k, 1, axis=1) + 0.5 * k + 0.25 * np.roll(k, -1, axis=1)


def lap_T(A):
    P, n = paths(A)
    ds, kappa = phys.geometry_batch(P)
    T = phys.lap_sim(ds, smooth_k(kappa), drag, ay_lim=AY_LIM, a_brk=A_BRK)
    viol = np.maximum(0.0, n - hi[None]) ** 2 + np.maximum(0.0, lo[None] - n) ** 2
    pen = 200.0 * viol.sum(axis=1)
    d2 = np.roll(A, -1, axis=1) - 2 * A + np.roll(A, 1, axis=1)
    reg = 1e-4 * (d2 ** 2).sum(axis=1)
    return T, pen, reg


H = 0.03
calls = [0]
hist = []


def fg(a):
    A = np.repeat(a[None], nk + 1, axis=0)
    A[1:] += H * np.eye(nk)
    T, pen, reg = lap_T(A)
    f = T + pen + reg
    g = (f[1:] - f[0]) / H
    calls[0] += 1
    hist.append((T[0], pen[0]))
    if calls[0] % 10 == 1:
        print(f"  eval {calls[0]:4d}: T={T[0]:.3f} pen={pen[0]:.4f} reg={reg[0]:.4f}  |g|={np.linalg.norm(g):.4f}  t={time.time()-t0:.0f}s", flush=True)
    return float(f[0]), g


a0 = np.zeros(nk)
if WARM:
    w = np.load(WARM)
    # warm start: project the previous offset function onto the new knots
    a0 = np.interp(s_k, s_ref, w["n"], period=L)
t0 = time.time()
T0, pen0, _ = lap_T(np.zeros((1, nk)))
print(f"current line under this model: T={T0[0]:.3f}", flush=True)
# box bounds at knots
lo_k = np.interp(s_k, s_ref, lo)
hi_k = np.interp(s_k, s_ref, hi)
a0 = np.clip(a0, lo_k, hi_k)
res = minimize(fg, a0, jac=True, method="L-BFGS-B", bounds=list(zip(lo_k, hi_k)), options=dict(maxiter=ITERS, maxfun=ITERS + 30, ftol=1e-9, gtol=1e-6))
a = res.x
T1, pen1, reg1 = lap_T(a[None])
P, n = paths(a[None])
P, n = P[0], n[0]
n = np.clip(n, lo, hi)
P = r + n[:, None] * nrm
ds, kappa = phys.geometry_batch(P[None])
T2, tr, cap = phys.lap_sim(ds, smooth_k(kappa), drag, ay_lim=AY_LIM, a_brk=A_BRK, return_trace=True)
print(f"optimised: T={T1[0]:.3f} (pen {pen1[0]:.5f}); after clipping to bounds T={T2[0]:.3f};  gain vs current {T0[0]-T2[0]:+.3f} s/lap  [{res.message}] evals={calls[0]} time={time.time()-t0:.0f}s", flush=True)
print(f"offset n: min={n.min():.2f} max={n.max():.2f} rms={np.sqrt(np.mean(n*n)):.2f}; share |n|>0.5m: {100*np.mean(np.abs(n)>0.5):.0f}%  >1m: {100*np.mean(np.abs(n)>1.0):.0f}%  >2m: {100*np.mean(np.abs(n)>2.0):.0f}%")
print(f"path length: {ds.sum():.1f} (current {ds0.sum():.1f})")
np.savez(OUT, a=a, n=n, P=P, T_cur=T0[0], T_opt=T2[0], v=tr[0], cap=cap[0], kappa=smooth_k(kappa)[0], ds=ds[0],
         l_new=l_clr - n, r_new=r_clr + n, ay_lim=AY_LIM, a_brk=A_BRK, margin=MARGIN)
