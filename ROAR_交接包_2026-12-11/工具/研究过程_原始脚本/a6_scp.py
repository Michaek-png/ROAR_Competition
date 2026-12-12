"""Sequential convex programming for a minimum-TIME line under the drag-aware model.

Each iteration:
  1. exact dT/dn at every raceline point by batched finite differences on the full lap model
  2. Gauss-Newton Hessian from the cornering-drag term:  T ~ sum_i c_i * D(v_i^2 kappa_i),  c_i = adjoint
  3. box-constrained QP (exact wall bounds at every point) solved by ADMM
  4. accept / reject on the true model, adapt the proximal weight

usage: a6_scp.py base.npz modelfit.npz <phys dir> out.npz [ay_lim] [a_brk] [a_brk_turn] [margin] [iters] [warm.npz]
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
ITERS = int(sys.argv[9]) if len(sys.argv) > 9 else 30
WARM = sys.argv[10] if len(sys.argv) > 10 else None
K2, K4 = float(fit["k2"]), float(fit["k4"])
DS = 2.0
I0 = 2575  # roll so that index 0 sits at top speed on the main straight (v ~ V_TOP, cap not binding)
V0 = 71.5

r_o, l_o, r_clr_o = base["r"], base["l_clr"], base["r_clr"]
M = len(r_o)
r = np.roll(r_o, -I0, axis=0)
l_clr = np.roll(l_o, -I0)
r_clr = np.roll(r_clr_o, -I0)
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


def ddrag(ay):
    return 2 * K2 * ay + 4 * K4 * ay ** 3


def brake_cap(ratio):
    # same 3-zone shape as the submission (no handbrake zone): straight -> turn
    return np.where(ratio < 0.15, A_BRK, np.where(ratio < 0.35, A_BRK_TURN + (A_BRK - A_BRK_TURN) * (0.35 - ratio) / 0.20, A_BRK_TURN))


def smooth_k(k):
    return 0.25 * np.roll(k, 1, axis=-1) + 0.5 * k + 0.25 * np.roll(k, -1, axis=-1)


def sweeps(ds, k_abs, trace=False):
    """ds, k_abs: (B, M). One backward + one forward sweep (index 0 = top-speed point)."""
    B = ds.shape[0]
    cap = np.minimum(np.sqrt(AY_LIM / np.maximum(k_abs, 1e-9)), 200.0)
    for i in range(M - 1, -1, -1):
        j = i + 1 if i + 1 < M else 0
        vn = cap[:, j]
        ay = np.minimum(vn * vn * k_abs[:, i], AY_LIM)
        ratio = ay / AY_LIM
        dec = brake_cap(ratio) * np.sqrt(np.maximum(0.0, 1.0 - ratio * ratio)) + drag(ay)
        cap[:, i] = np.minimum(cap[:, i], np.sqrt(vn * vn + 2.0 * dec * ds[:, i]))
    v = np.minimum(cap[:, 0], V0)
    T = np.zeros(B)
    tr = np.zeros((B, M + 1)) if trace else None
    for i in range(M):
        j = i + 1 if i + 1 < M else 0
        if trace:
            tr[:, i] = v
        ay = np.minimum(v * v * k_abs[:, i], 45.0)
        acc = phys.a_eng(v) - drag(ay)
        vn = np.sqrt(np.maximum(v * v + 2.0 * acc * ds[:, i], 4.0))
        vn = np.minimum(vn, cap[:, j])
        T += 2.0 * ds[:, i] / (v + vn)
        v = vn
    if trace:
        tr[:, M] = v
        return T, tr, cap
    return T


def path(n):
    return r + n[:, None] * nrm


def evaluate(n, trace=False):
    P = path(n)[None]
    ds, kap = phys.geometry_batch(P)
    return sweeps(ds, np.abs(smooth_k(kap)), trace=trace), ds[0], smooth_k(kap)[0]


def fd_gradient(n, h=2e-4, chunk=256):
    P0 = path(n)
    G = np.zeros(M)
    T0 = None
    for a in range(0, M, chunk):
        idx = np.arange(a, min(M, a + chunk))
        B = len(idx) + 1
        P = np.repeat(P0[None], B, axis=0)
        P[np.arange(1, B), idx] += h * nrm[idx]
        ds, kap = phys.geometry_batch(P)
        T = sweeps(ds, np.abs(smooth_k(kap)))
        G[idx] = (T[1:] - T[0]) / h
        T0 = T[0]
    return T0, G


def adjoint_c(ds, k_abs, v, cap):
    """c_i = dT/dD_i >= 0 : lap-time cost of one unit of extra deceleration on segment i (0 where capped)."""
    lam_next = 0.0
    c = np.zeros(M)
    # t_i = 2 ds_i/(v_i+v_{i+1}); v has M+1 entries
    for i in range(M - 1, -1, -1):
        vi, vn = v[i], v[i + 1]
        ti = 2.0 * ds[i] / (vi + vn)
        dti = -ti / (vi + vn)
        lam_vn = dti + lam_next  # dT/dv_{i+1}: lam_next already holds the contribution from later segments
        ay = min(vi * vi * k_abs[i], 45.0)
        acc = float(phys.a_eng(np.float64(vi))) - (K2 * ay * ay + K4 * ay ** 4)
        f2 = vi * vi + 2.0 * acc * ds[i]
        f = np.sqrt(max(f2, 4.0))
        j = i + 1 if i + 1 < M else 0
        unclipped = f <= cap[j] + 1e-12 and f2 > 4.0
        if unclipped:
            c[i] = -lam_vn * ds[i] / f
            eps = 1e-3
            da = (float(phys.a_eng(np.float64(vi + eps))) - float(phys.a_eng(np.float64(vi)))) / eps
            dD = ddrag(ay) * 2.0 * vi * k_abs[i] if vi * vi * k_abs[i] < 45.0 else 0.0
            dfdv = (vi + (da - dD) * ds[i]) / f
        else:
            dfdv = 0.0
        lam_next = dti + lam_vn * dfdv
    return c


# linear curvature operator: kappa_sm(n0 + dn) ~ kappa_sm(n0) + S D2 dn
e = np.ones(M)
D2 = sp.diags([e, -2 * e, e, e, e], [-1, 0, 1, M - 1, -(M - 1)], shape=(M, M), format="csc") / (DS * DS)
S = sp.diags([0.25 * e, 0.5 * e, 0.25 * e, 0.25 * e, 0.25 * e], [-1, 0, 1, M - 1, -(M - 1)], shape=(M, M), format="csc")
J = (S @ D2).tocsc()


def solve_qp(H, q, l, u, iters=80):
    """min 0.5 x'Hx + q'x  s.t. l<=x<=u  -- Bertsekas projected Newton (H sparse SPD)."""
    H = H.tocsr()
    x = np.clip(np.zeros(M), l, u)

    def obj(z):
        return 0.5 * z @ (H @ z) + q @ z

    f = obj(x)
    it = 0
    for it in range(iters):
        g = H @ x + q
        pg = x - np.clip(x - g, l, u)
        eps = min(1e-4, float(np.linalg.norm(pg)))
        bind = ((x <= l + eps) & (g > 0)) | ((x >= u - eps) & (g < 0))
        free = ~bind
        if np.max(np.abs(pg)) < 1e-9 or free.sum() == 0:
            break
        idx = np.where(free)[0]
        Hff = H[idx][:, idx].tocsc()
        d = np.zeros(M)
        d[idx] = -splu(Hff).solve(g[idx])
        d[bind] = -g[bind]
        alpha = 1.0
        ok = False
        for _ in range(30):
            xn = np.clip(x + alpha * d, l, u)
            fn = obj(xn)
            # Armijo on the projection arc
            dec = g[free] @ (x[free] - xn[free]) * 1.0 + g[bind] @ (x[bind] - xn[bind])
            if fn <= f - 1e-4 * dec or fn < f - 1e-14:
                ok = True
                break
            alpha *= 0.5
        if not ok:
            break
        if f - fn < 1e-13 * max(1.0, abs(f)):
            x, f = xn, fn
            break
        x, f = xn, fn
    return x, it


n = np.zeros(M)
if WARM:
    n = np.clip(np.roll(np.load(WARM)["n"], -I0), lo, hi)
t0 = time.time()
(T, tr, cap), ds_c, kap_c = evaluate(n, trace=True)
T_cur = float(T[0])
(Tb, trb, capb), _, _ = evaluate(np.zeros(M), trace=True)
print(f"M={M} ay_lim={AY_LIM} a_brk={A_BRK} a_brk_turn={A_BRK_TURN} margin={MARGIN}  current line T={float(Tb[0]):.3f}  start T={T_cur:.3f}  cap[0]={capb[0,0]:.1f} v_end={trb[0,-1]:.2f}", flush=True)
T_base = float(Tb[0])
delta = 0.30
for it in range(ITERS):
    T0, G = fd_gradient(n)
    c = adjoint_c(ds_c, np.abs(kap_c), tr[0], cap[0])
    v = tr[0, :M]
    W = c * (K2 * v ** 4 + 6.0 * K4 * v ** 8 * kap_c ** 2)
    W = np.maximum(W, 0.02 * np.median(W[W > 0]))
    JW = (J.T @ sp.diags(W) @ J).tocsc()
    rho = 1e-3 * float(np.median(JW.diagonal()))
    if it == 0:
        # directional-derivative sanity check of the FD gradient on a smooth bump
        sgrid = np.arange(M)
        dvec = np.exp(-0.5 * ((sgrid - 1400) / 25.0) ** 2)
        eps_t = 0.02
        (Tp, _, _), _, _ = evaluate(np.clip(n + eps_t * dvec, lo, hi), trace=True)
        print(f"   grad check: FD-dir {(float(Tp[0]) - T_cur) / eps_t:+.5e}  vs  G.d {float(G @ dvec):+.5e};  |G| med={np.median(np.abs(G)):.2e} max={np.abs(G).max():.2e}  W med={np.median(W):.2e} rho={rho:.2e}", flush=True)
    accepted = False
    for attempt in range(6):
        H = (2.0 * (JW + rho * sp.identity(M, format="csc"))).tocsc()
        l_b = np.maximum(lo - n, -delta)
        u_b = np.minimum(hi - n, delta)
        dn, qp_it = solve_qp(H, G, l_b, u_b)
        n_try = np.clip(n + dn, lo, hi)
        (T1, tr1, cap1), ds1, kap1 = evaluate(n_try, trace=True)
        pred = float(G @ dn + 0.5 * dn @ (H @ dn))
        if float(T1[0]) < T_cur - 1e-7:
            accepted = True
            break
        delta /= 3.0
    if not accepted:
        print(f"it {it:2d}: no improving step (delta={delta:.4f}); stop", flush=True)
        break
    act = T_cur - float(T1[0])
    print(f"it {it:2d}: T={float(T1[0]):.4f} (gain {act:+.4f}, pred {-pred:+.4f})  max|dn|={np.abs(dn).max():.3f} rms dn={np.sqrt(np.mean(dn*dn)):.3f}  delta={delta:.3f} qp_it={qp_it}  total gain vs current line {T_base-float(T1[0]):+.3f}  t={time.time()-t0:.0f}s", flush=True)
    n, T_cur, tr, cap, ds_c, kap_c = n_try, float(T1[0]), tr1, cap1, ds1, kap1
    if act > 0.5 * (-pred):
        delta = min(delta * 1.5, 1.0)
    elif act < 0.2 * (-pred):
        delta = max(delta / 2.0, 0.01)
    if act < 1e-4 and it > 3:
        break

P = path(n)
n_o = np.roll(n, I0)
P_o = np.roll(P, I0, axis=0)
print(f"FINAL T={T_cur:.3f}  gain vs current line {T_base-T_cur:+.3f} s/lap;  n: min={n.min():.2f} max={n.max():.2f} rms={np.sqrt(np.mean(n*n)):.2f}; |n|>0.25: {100*np.mean(np.abs(n)>0.25):.0f}% >0.5: {100*np.mean(np.abs(n)>0.5):.0f}% >1: {100*np.mean(np.abs(n)>1):.0f}% >2: {100*np.mean(np.abs(n)>2):.0f}%", flush=True)
np.savez(OUT, n=n_o, P=P_o, l_new=l_o - n_o, r_new=r_clr_o + n_o, T_cur=T_base, T_opt=T_cur,
         v=np.roll(tr[0, :M], I0), cap=np.roll(cap[0], I0), kappa=np.roll(kap_c, I0), ds=np.roll(ds_c, I0),
         v_base=np.roll(trb[0, :M], I0), ay_lim=AY_LIM, a_brk=A_BRK, a_brk_turn=A_BRK_TURN, margin=MARGIN)
