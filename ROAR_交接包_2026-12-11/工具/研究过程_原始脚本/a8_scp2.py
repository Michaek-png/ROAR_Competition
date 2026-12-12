"""Minimum-time racing line under the drag-aware lap model: SCP with an exact adjoint gradient.

usage: a8_scp2.py base.npz modelfit.npz <phys dir> out.npz [ay_lim] [a_brk] [a_brk_turn] [margin] [iters] [warm.npz]
"""
import sys
import time
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

sys.path.insert(0, sys.argv[3])
import phys

base = np.load(sys.argv[1])
fit = np.load(sys.argv[2])
OUT = sys.argv[4]
AY_LIM = float(sys.argv[5]) if len(sys.argv) > 5 else 26.0
A_BRK = float(sys.argv[6]) if len(sys.argv) > 6 else 16.9
A_BRK_TURN = float(sys.argv[7]) if len(sys.argv) > 7 else 8.0
MARGIN = float(sys.argv[8]) if len(sys.argv) > 8 else 0.24
ITERS = int(sys.argv[9]) if len(sys.argv) > 9 else 40
WARM = sys.argv[10] if len(sys.argv) > 10 else None
K2, K4 = float(fit["k2"]), float(fit["k4"])
I0 = 2575  # index 0 := top-speed point on the main straight
V0 = 71.5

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
hi = np.maximum(l_clr - MARGIN, 0.0)
lo = np.minimum(-(r_clr - MARGIN), 0.0)


def drag(ay):
    a2 = ay * ay
    return K2 * a2 + K4 * a2 * a2


def brake_cap(ratio):
    return np.where(ratio < 0.15, A_BRK, np.where(ratio < 0.35, A_BRK_TURN + (A_BRK - A_BRK_TURN) * (0.35 - ratio) / 0.20, A_BRK_TURN))


def f_fun(v, k, ds):
    ay = np.minimum(v * v * k, 45.0)
    acc = phys.a_eng(v) - drag(ay)
    return np.sqrt(np.maximum(v * v + 2.0 * acc * ds, 4.0))


def g_fun(c, k, ds):
    ay = np.minimum(c * c * k, AY_LIM)
    ratio = ay / AY_LIM
    dec = brake_cap(ratio) * np.sqrt(np.maximum(0.0, 1.0 - ratio * ratio)) + drag(ay)
    return np.sqrt(c * c + 2.0 * dec * ds)


def vlat_fun(k):
    return np.minimum(np.sqrt(AY_LIM / np.maximum(k, 1e-9)), 200.0)


def path(n):
    return r + n[:, None] * nrm


def geom(n):
    P = path(n)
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
    vlat = vlat_fun(k)
    cap = vlat.copy()
    for i in range(M - 1, -1, -1):
        j = i + 1 if i + 1 < M else 0
        g = float(g_fun(cap[j], k[i], ds[i]))
        if g < cap[i]:
            cap[i] = g
    v = np.empty(M + 1)
    v[0] = min(cap[0], V0)
    for i in range(M):
        j = i + 1 if i + 1 < M else 0
        f = float(f_fun(v[i], k[i], ds[i]))
        v[i + 1] = min(f, cap[j])
    T = float(np.sum(2.0 * ds / (v[:-1] + v[1:])))
    return T, v, cap, vlat


def gradient(n):
    """Exact dT/dn (adjoint through both sweeps + exact geometry Jacobians). Returns T, G, sim state, c (dT/dD)."""
    ds, kr = geom(n)
    kap = smooth(kr)
    k = np.abs(kap)
    T, v, cap, vlat = simulate(ds, kap)
    capn = np.roll(cap, -1)
    vi, vn = v[:-1], v[1:]
    f = f_fun(vi, k, ds)
    unclipped = f <= capn
    ev, ek, es = 1e-4, 1e-8, 1e-5
    f_v = (f_fun(vi + ev, k, ds) - f_fun(vi - ev, k, ds)) / (2 * ev)
    f_k = (f_fun(vi, k + ek, ds) - f_fun(vi, np.maximum(k - ek, 0), ds)) / (ek + np.minimum(k, ek))
    f_s = (f_fun(vi, k, ds + es) - f_fun(vi, k, ds - es)) / (2 * es)
    g = g_fun(capn, k, ds)
    rec = g < vlat
    g_c = (g_fun(capn + ev, k, ds) - g_fun(capn - ev, k, ds)) / (2 * ev)
    g_k = (g_fun(capn, k + ek, ds) - g_fun(capn, np.maximum(k - ek, 0), ds)) / (ek + np.minimum(k, ek))
    g_s = (g_fun(capn, k, ds + es) - g_fun(capn, k, ds - es)) / (2 * es)
    t = 2.0 * ds / (vi + vn)
    dt_dv = -t / (vi + vn)  # same for v_i and v_{i+1}
    dT_dk = np.zeros(M)
    dT_ds = 2.0 / (vi + vn)
    mu = np.zeros(M + 1)  # dT/dcap_j (index M == wrap to 0, ignored)
    c = np.zeros(M)
    lam = 0.0  # will hold dT/dv_{i+1} contributions from segments > i
    for i in range(M - 1, -1, -1):
        lam_n = dt_dv[i] + lam  # total dT/dv_{i+1}
        if unclipped[i]:
            dT_dk[i] += lam_n * f_k[i]
            dT_ds[i] += lam_n * f_s[i]
            c[i] = -lam_n * ds[i] / f[i]
            lam = dt_dv[i] + lam_n * f_v[i]
        else:
            mu[i + 1] += lam_n
            lam = dt_dv[i]
    for i in range(M):
        if mu[i] == 0.0:
            continue
        if rec[i]:
            mu[i + 1] += mu[i] * g_c[i]
            dT_dk[i] += mu[i] * g_k[i]
            dT_ds[i] += mu[i] * g_s[i]
        elif vlat[i] < 200.0:
            dT_dk[i] += mu[i] * (-0.5 * vlat[i] / max(k[i], 1e-9))
    dT_dkap = dT_dk * np.sign(kap)
    a = smooth(dT_dkap)  # S is symmetric: dT/dkappa_raw
    # geometry Jacobians by stride-5 finite differences
    h = 1e-5
    G = np.zeros(M)
    Kd = np.zeros((3, M))  # d kappa_raw[i] / d n[i-1], n[i], n[i+1]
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
            Kd[1 - off, ii] = dk[ii]  # row 0: wrt n[i-1]... (off=+1 -> i = idx+1 -> derivative wrt n[i-1])
        for off in (-1, 0):
            ii = (idx + off) % M
            G[idx] += dT_ds[ii] * dd[ii]
    return T, G, (ds, kap, v, cap), c, Kd


def solve_qp(H, q, l, u, iters=80):
    """min 0.5 x'Hx + q'x  s.t. l<=x<=u  -- projected Newton (H sparse SPD)."""
    H = H.tocsr()
    x = np.clip(np.zeros(M), l, u)

    def obj(z):
        return 0.5 * z @ (H @ z) + q @ z

    fv = obj(x)
    it = 0
    for it in range(iters):
        g = H @ x + q
        pg = x - np.clip(x - g, l, u)
        eps = min(1e-4, float(np.linalg.norm(pg)))
        bind = ((x <= l + eps) & (g > 0)) | ((x >= u - eps) & (g < 0))
        free = ~bind
        if np.max(np.abs(pg)) < 1e-10 or free.sum() == 0:
            break
        idx = np.where(free)[0]
        d = np.zeros(M)
        d[idx] = -splu(H[idx][:, idx].tocsc()).solve(g[idx])
        d[bind] = -g[bind]
        alpha, ok = 1.0, False
        for _ in range(30):
            xn = np.clip(x + alpha * d, l, u)
            fn = obj(xn)
            if fn <= fv - 1e-4 * (g @ (x - xn)):
                ok = True
                break
            alpha *= 0.5
        if not ok:
            break
        done = fv - fn < 1e-12 * max(1.0, abs(fv))
        x, fv = xn, fn
        if done:
            break
    return x, it


n = np.zeros(M)
if WARM:
    n = np.clip(np.roll(np.load(WARM)["n"], -I0), lo, hi)
t0 = time.time()
T_base, _, st0, _, _ = gradient(np.zeros(M))
T_cur, G, st, c, Kd = gradient(n)
print(f"M={M} ay_lim={AY_LIM} a_brk={A_BRK} a_brk_turn={A_BRK_TURN} margin={MARGIN}  current line T={T_base:.3f}  start T={T_cur:.3f}  cap[0]={st0[3][0]:.1f} v_end={st0[2][-1]:.2f}", flush=True)
# gradient check on smooth bumps
for centre in (300, 900, 1400, 2100):
    dvec = np.exp(-0.5 * ((np.arange(M) - centre) / 20.0) ** 2)
    e = 0.01
    Tp = simulate(*[x for x in (lambda d, k: (d, smooth(k)))(*geom(n + e * dvec))])[0]
    Tm = simulate(*[x for x in (lambda d, k: (d, smooth(k)))(*geom(n - e * dvec))])[0]
    print(f"   grad check @{centre}: central FD {(Tp - Tm) / (2 * e):+.5e}   adjoint {float(G @ dvec):+.5e}", flush=True)

delta = 0.25
e1 = np.ones(M)
Smat = sp.diags([0.25 * e1, 0.5 * e1, 0.25 * e1, 0.25 * e1, 0.25 * e1], [-1, 0, 1, M - 1, -(M - 1)], shape=(M, M), format="csc")
for it in range(ITERS):
    ds_c, kap_c, v_c, cap_c = st
    v = v_c[:M]
    W = c * (K2 * v ** 4 + 6.0 * K4 * v ** 8 * kap_c ** 2)
    W = np.maximum(W, 0.02 * np.median(W[W > 0]))
    Kmat = sp.diags([Kd[0, 1:], Kd[1], Kd[2, :-1], [Kd[2, -1]], [Kd[0, 0]]], [-1, 0, 1, -(M - 1), M - 1], shape=(M, M), format="csc")
    J = (Smat @ Kmat).tocsc()
    JW = (J.T @ sp.diags(W) @ J).tocsc()
    rho = 1e-3 * float(np.median(JW.diagonal()))
    accepted = False
    for attempt in range(8):
        H = (2.0 * (JW + rho * sp.identity(M, format="csc"))).tocsc()
        dn, qp_it = solve_qp(H, G, np.maximum(lo - n, -delta), np.minimum(hi - n, delta))
        n_try = np.clip(n + dn, lo, hi)
        ds1, kr1 = geom(n_try)
        T1 = simulate(ds1, smooth(kr1))[0]
        pred = float(G @ dn + 0.5 * dn @ (H @ dn))
        if T1 < T_cur - 1e-7:
            accepted = True
            break
        delta /= 3.0
    if not accepted:
        print(f"it {it:2d}: no improving step (delta={delta:.5f}); stop", flush=True)
        break
    act = T_cur - T1
    print(f"it {it:2d}: T={T1:.4f} (gain {act:+.4f}, pred {-pred:+.4f})  max|dn|={np.abs(dn).max():.3f} rms={np.sqrt(np.mean(dn*dn)):.3f} delta={delta:.3f} qp_it={qp_it}  total gain {T_base-T1:+.3f} s/lap  t={time.time()-t0:.0f}s", flush=True)
    n = n_try
    T_cur, G, st, c, Kd = gradient(n)
    if act > 0.5 * (-pred):
        delta = min(delta * 1.6, 1.5)
    elif act < 0.2 * (-pred):
        delta = max(delta / 2.0, 0.005)
    if act < 2e-4 and it > 5:
        break

ds_c, kap_c, v_c, cap_c = st
print(f"FINAL T={T_cur:.3f}  gain vs current line {T_base-T_cur:+.3f} s/lap;  n: min={n.min():.2f} max={n.max():.2f} rms={np.sqrt(np.mean(n*n)):.2f}; |n|>0.25: {100*np.mean(np.abs(n)>0.25):.0f}% >0.5: {100*np.mean(np.abs(n)>0.5):.0f}% >1: {100*np.mean(np.abs(n)>1):.0f}% >2: {100*np.mean(np.abs(n)>2):.0f}%  len={ds_c.sum():.1f}", flush=True)
n_o = np.roll(n, I0)
np.savez(OUT, n=n_o, P=np.roll(path(n), I0, axis=0), l_new=l_o - n_o, r_new=rc_o + n_o, T_cur=T_base, T_opt=T_cur,
         v=np.roll(v_c[:M], I0), cap=np.roll(cap_c, I0), kappa=np.roll(kap_c, I0), ds=np.roll(ds_c, I0),
         v_base=np.roll(st0[2][:M], I0), kappa_base=np.roll(st0[1], I0), ay_lim=AY_LIM, a_brk=A_BRK, a_brk_turn=A_BRK_TURN, margin=MARGIN)
