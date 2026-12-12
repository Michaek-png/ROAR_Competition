"""Minimum-time line under the drag-aware model: smooth knot parameterisation + exact adjoint gradient + L-BFGS-B.

usage: a9_opt.py base.npz modelfit.npz out.npz [ay_lim] [a_brk] [a_brk_turn] [margin] [maxfun] [knot_pts] [warm.npz]
"""
import math
import sys
import time
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

base = np.load(sys.argv[1])
fit = np.load(sys.argv[2])
OUT = sys.argv[3]
AY = float(sys.argv[4]) if len(sys.argv) > 4 else 26.0
A_BRK = float(sys.argv[5]) if len(sys.argv) > 5 else 16.9
A_BRK_TURN = float(sys.argv[6]) if len(sys.argv) > 6 else 8.0
MARGIN_ARG = sys.argv[7] if len(sys.argv) > 7 else "0.24"
MARGIN_FILE = MARGIN_ARG if MARGIN_ARG.endswith(".npy") else None   # per-raceline-index margin (original index order); >= 50 freezes the point
MARGIN = 0.24 if MARGIN_FILE else float(MARGIN_ARG)
MAXFUN = int(sys.argv[8]) if len(sys.argv) > 8 else 3000
KP = float(sys.argv[9]) if len(sys.argv) > 9 else 5.0
WARM = sys.argv[10] if len(sys.argv) > 10 else None
K2, K4 = float(fit["k2"]), float(fit["k4"])
ENG_A0, ENG_C, V_TAPER0, V_TOP = 4.891, 0.04647, 68.8, 71.62
A_T0 = ENG_A0 - ENG_C * V_TAPER0
I0, V0 = 2575, 71.5

r_o, l_o, rc_o = base["r"], base["l_clr"], base["r_clr"]
M = len(r_o)
r = np.roll(r_o, -I0, axis=0)
l_clr = np.roll(l_o, -I0)
r_clr = np.roll(rc_o, -I0)
seg = np.roll(r, -1, axis=0) - r
tang = seg / np.linalg.norm(seg, axis=1)[:, None]
tc = tang + np.roll(tang, 1, axis=0)
tc /= np.linalg.norm(tc, axis=1)[:, None]
nrm = np.column_stack([-tc[:, 1], tc[:, 0]])
if MARGIN_FILE:
    MARG = np.roll(np.load(MARGIN_FILE).astype(float), -I0)
else:
    MARG = np.full(M, MARGIN)
hi = np.maximum(l_clr - MARG, 0.0)
lo = np.minimum(-(r_clr - MARG), 0.0)

# ---------- scalar (fast) model ----------

def a_eng_s(v):
    if v > V_TAPER0:
        return max(A_T0 * (V_TOP - v) / (V_TOP - V_TAPER0), 0.0)
    return ENG_A0 - ENG_C * v


def f_s(v, k, ds):
    ay = min(v * v * k, 45.0)
    a2 = ay * ay
    x = v * v + 2.0 * (a_eng_s(v) - (K2 * a2 + K4 * a2 * a2)) * ds
    return math.sqrt(x) if x > 4.0 else 2.0


def g_s(c, k, ds):
    ay = min(c * c * k, AY)
    ratio = ay / AY
    if ratio < 0.15:
        bc = A_BRK
    elif ratio < 0.35:
        bc = A_BRK_TURN + (A_BRK - A_BRK_TURN) * (0.35 - ratio) / 0.20
    else:
        bc = A_BRK_TURN
    a2 = ay * ay
    return math.sqrt(c * c + 2.0 * (bc * math.sqrt(max(0.0, 1.0 - ratio * ratio)) + K2 * a2 + K4 * a2 * a2) * ds)


# ---------- vectorised versions (for partial derivatives) ----------

def a_eng_v(v):
    return np.where(v > V_TAPER0, np.maximum(A_T0 * (V_TOP - v) / (V_TOP - V_TAPER0), 0.0), ENG_A0 - ENG_C * v)


def f_v(v, k, ds):
    ay = np.minimum(v * v * k, 45.0)
    a2 = ay * ay
    return np.sqrt(np.maximum(v * v + 2.0 * (a_eng_v(v) - (K2 * a2 + K4 * a2 * a2)) * ds, 4.0))


def g_v(c, k, ds):
    ay = np.minimum(c * c * k, AY)
    ratio = ay / AY
    bc = np.where(ratio < 0.15, A_BRK, np.where(ratio < 0.35, A_BRK_TURN + (A_BRK - A_BRK_TURN) * (0.35 - ratio) / 0.20, A_BRK_TURN))
    a2 = ay * ay
    return np.sqrt(c * c + 2.0 * (bc * np.sqrt(np.maximum(0.0, 1.0 - ratio * ratio)) + K2 * a2 + K4 * a2 * a2) * ds)


def geom(n):
    P = r + n[:, None] * nrm
    Pn = np.roll(P, -1, axis=0)
    Pp = np.roll(P, 1, axis=0)
    v1, v2, v3 = P - Pp, Pn - P, Pn - Pp
    d1 = np.linalg.norm(v1, axis=1)
    d2 = np.linalg.norm(v2, axis=1)
    d3 = np.linalg.norm(v3, axis=1)
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    return d2, 2.0 * cross / np.maximum(d1 * d2 * d3, 1e-12)


def smooth(k):
    return 0.25 * np.roll(k, 1) + 0.5 * k + 0.25 * np.roll(k, -1)


def simulate(ds, kap):
    k = np.abs(kap)
    vlat = np.minimum(np.sqrt(AY / np.maximum(k, 1e-9)), 200.0)
    kl, dl = k.tolist(), ds.tolist()
    cap = vlat.tolist()
    nxt = cap[0]
    for i in range(M - 1, -1, -1):
        g = g_s(nxt, kl[i], dl[i])
        if g < cap[i]:
            cap[i] = g
        nxt = cap[i]
    v = [0.0] * (M + 1)
    v[0] = min(cap[0], V0)
    cur = v[0]
    for i in range(M):
        f = f_s(cur, kl[i], dl[i])
        c = cap[i + 1] if i + 1 < M else cap[0]
        cur = f if f < c else c
        v[i + 1] = cur
    v = np.array(v)
    cap = np.array(cap)
    return float(np.sum(2.0 * ds / (v[:-1] + v[1:]))), v, cap, vlat


def time_and_grad(n):
    ds, kr = geom(n)
    kap = smooth(kr)
    k = np.abs(kap)
    T, v, cap, vlat = simulate(ds, kap)
    capn = np.roll(cap, -1)
    vi, vn = v[:-1], v[1:]
    f = f_v(vi, k, ds)
    uncl = (f <= capn).tolist()
    ev, ek, es = 1e-4, 1e-8, 1e-5
    fv = ((f_v(vi + ev, k, ds) - f_v(vi - ev, k, ds)) / (2 * ev)).tolist()
    fk = ((f_v(vi, k + ek, ds) - f_v(vi, np.maximum(k - ek, 0), ds)) / (ek + np.minimum(k, ek))).tolist()
    fs = ((f_v(vi, k, ds + es) - f_v(vi, k, ds - es)) / (2 * es)).tolist()
    g = g_v(capn, k, ds)
    rec = (g < vlat).tolist()
    gc = ((g_v(capn + ev, k, ds) - g_v(capn - ev, k, ds)) / (2 * ev)).tolist()
    gk = ((g_v(capn, k + ek, ds) - g_v(capn, np.maximum(k - ek, 0), ds)) / (ek + np.minimum(k, ek))).tolist()
    gs = ((g_v(capn, k, ds + es) - g_v(capn, k, ds - es)) / (2 * es)).tolist()
    t = 2.0 * ds / (vi + vn)
    dtdv = (-t / (vi + vn)).tolist()
    dT_dk = [0.0] * M
    dT_ds = (2.0 / (vi + vn)).tolist()
    mu = [0.0] * (M + 1)
    lam = 0.0
    for i in range(M - 1, -1, -1):
        lam_n = dtdv[i] + lam
        if uncl[i]:
            dT_dk[i] += lam_n * fk[i]
            dT_ds[i] += lam_n * fs[i]
            lam = dtdv[i] + lam_n * fv[i]
        else:
            mu[i + 1] += lam_n
            lam = dtdv[i]
    vl, kl = vlat.tolist(), k.tolist()
    for i in range(M):
        m_i = mu[i]
        if m_i == 0.0:
            continue
        if rec[i]:
            mu[i + 1] += m_i * gc[i]
            dT_dk[i] += m_i * gk[i]
            dT_ds[i] += m_i * gs[i]
        elif vl[i] < 200.0:
            dT_dk[i] += m_i * (-0.5 * vl[i] / max(kl[i], 1e-9))
    a = smooth(np.array(dT_dk) * np.sign(kap))
    b = np.array(dT_ds)
    h = 1e-5
    G = np.zeros(M)
    for s in range(5):
        idx = np.arange(s, M, 5)
        dn = np.zeros(M)
        dn[idx] = h
        ds2, kr2 = geom(n + dn)
        dk = (kr2 - kr) / h
        dd = (ds2 - ds) / h
        for off in (-1, 0, 1):
            ii = (idx + off) % M
            G[idx] += a[ii] * dk[ii]
        for off in (-1, 0):
            ii = (idx + off) % M
            G[idx] += b[ii] * dd[ii]
    return T, G, (ds, kap, v, cap)


# ---------- knot parameterisation ----------
L = M * 2.0
s_ref = np.arange(M) * 2.0
nk = int(round(M / KP))
s_k = np.arange(nk) * (L / nk)
Wk = np.zeros((M, nk))
for j in range(nk):
    e = np.zeros(nk + 1)
    e[j] = 1.0
    if j == 0:
        e[-1] = 1.0
    Wk[:, j] = CubicSpline(np.append(s_k, L), e, bc_type="periodic")(s_ref)

PEN = 2000.0
EPS_B = 0.01
hi_p = np.where(hi - lo > 4 * EPS_B, hi - EPS_B, hi)
lo_p = np.where(hi - lo > 4 * EPS_B, lo + EPS_B, lo)
calls = [0]
t0 = time.time()
best = [1e9, None]


def fg(a):
    n = Wk @ a
    T, G, _ = time_and_grad(n)
    over = np.maximum(0.0, n - hi_p)
    under = np.maximum(0.0, lo_p - n)
    pen = PEN * float(np.sum(over ** 2 + under ** 2))
    Gn = G + 2.0 * PEN * (over - under)
    calls[0] += 1
    if calls[0] % 200 == 1:
        print(f"  eval {calls[0]:5d}: T={T:.4f} pen={pen:.5f} maxviol={max(over.max(), under.max()):.3f}  t={time.time()-t0:.0f}s", flush=True)
    return T + pen, Wk.T @ Gn


T_base, _, st0 = time_and_grad(np.zeros(M))
a0 = np.zeros(nk)
if WARM:
    a0 = np.interp(s_k, s_ref, np.clip(np.roll(np.load(WARM)["n"], -I0), lo_p, hi_p), period=L)
print(f"M={M} knots={nk} ({L/nk:.1f} m) ay={AY} a_brk={A_BRK} a_brk_turn={A_BRK_TURN} margin={MARGIN}  current-line T={T_base:.4f}", flush=True)
res = minimize(fg, a0, jac=True, method="L-BFGS-B", options=dict(maxiter=MAXFUN, maxfun=MAXFUN, ftol=1e-12, gtol=1e-9, maxcor=30))
n = np.clip(Wk @ res.x, lo, hi)
T, G, st = time_and_grad(n)
ds_c, kap_c, v_c, cap_c = st
print(f"FINAL T={T:.4f}  gain vs current line {T_base-T:+.4f} s/lap  [{res.message}] evals={calls[0]} t={time.time()-t0:.0f}s", flush=True)
print(f"offset n: min={n.min():.2f} max={n.max():.2f} rms={np.sqrt(np.mean(n*n)):.2f}; |n|>0.25: {100*np.mean(np.abs(n)>0.25):.0f}% >0.5: {100*np.mean(np.abs(n)>0.5):.0f}% >1: {100*np.mean(np.abs(n)>1):.0f}% >2: {100*np.mean(np.abs(n)>2):.0f}%  len={ds_c.sum():.1f} (cur {st0[0].sum():.1f})", flush=True)
n_o = np.roll(n, I0)
np.savez(OUT, n=n_o, P=np.roll(r + n[:, None] * nrm, I0, axis=0), l_new=l_o - n_o, r_new=rc_o + n_o, T_cur=T_base, T_opt=T,
         v=np.roll(v_c[:M], I0), cap=np.roll(cap_c, I0), kappa=np.roll(kap_c, I0), ds=np.roll(ds_c, I0),
         v_base=np.roll(st0[2][:M], I0), cap_base=np.roll(st0[3], I0), kappa_base=np.roll(st0[1], I0),
         ay_lim=AY, a_brk=A_BRK, a_brk_turn=A_BRK_TURN, margin=MARGIN)
