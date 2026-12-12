"""Fit the cornering-drag law from telemetry: a_long(full throttle) = a_eng(v) - D(ay)."""
import sys
import numpy as np

base = np.load(sys.argv[1])
tel = np.load(sys.argv[2], allow_pickle=True)
r, v_plan, kappa, ds = (base[k] for k in ("r", "v", "kappa", "ds"))
M = len(r)
kappa_sm = 0.25 * np.roll(kappa, 1) + 0.5 * kappa + 0.25 * np.roll(kappa, -1)
D = tel["data"]
cols = list(tel["cols"])
c = {n: D[:, i] for i, n in enumerate(cols)}
t = c["t"]
dt = 0.05
v = np.hypot(c["vx"], c["vy"])
ci = c["ci"].astype(int)
thr, brk, hb = c["throttle"], c["brake"], c["hand_brake"]
yaw = c["yaw"]
vel_yaw = np.arctan2(c["vy"], c["vx"])
beta = (vel_yaw - yaw + np.pi) % (2 * np.pi) - np.pi
# course rate = d(vel_yaw)/dt -> true centripetal accel = v * course_rate
dvy = (np.roll(vel_yaw, -1) - np.roll(vel_yaw, 1) + np.pi) % (2 * np.pi) - np.pi
course_rate = dvy / (2 * dt)
ay_c = v * course_rate
a_long = (np.roll(v, -1) - np.roll(v, 1)) / (2 * dt)
ay_path = v * v * kappa_sm[ci]

ok = np.ones(len(t), bool)
ok[:60] = False
ok[-3:] = False
full = ok & (thr > 0.99)
for sh in (-2, -1, 1, 2):
    full &= np.roll(thr, sh) > 0.99
full &= v > 25

print(f"full-throttle samples: {full.sum()}")
print(f"centripetal ay (v*course_rate): p50={np.percentile(np.abs(ay_c[ok]),50):.1f} p90={np.percentile(np.abs(ay_c[ok]),90):.1f} p99={np.percentile(np.abs(ay_c[ok]),99):.1f} max={np.abs(ay_c[ok]).max():.1f}")
print(f"path ay (v^2*kappa):          p50={np.percentile(np.abs(ay_path[ok]),50):.1f} p90={np.percentile(np.abs(ay_path[ok]),90):.1f} p99={np.percentile(np.abs(ay_path[ok]),99):.1f} max={np.abs(ay_path[ok]).max():.1f}")

# engine curve from straight samples
ms = full & (np.abs(ay_c) < 1.0) & (v < 69.5)
A = np.column_stack([np.ones(ms.sum()), v[ms]])
ce, *_ = np.linalg.lstsq(A, a_long[ms], rcond=None)
print(f"engine fit (|ay|<1, v<69.5): a = {ce[0]:.3f} {ce[1]:+.5f} v   n={ms.sum()}  resid rms={np.std(a_long[ms]-A@ce):.3f}")
A2 = np.column_stack([np.ones(ms.sum()), v[ms], v[ms] ** 2])
ce2, *_ = np.linalg.lstsq(A2, a_long[ms], rcond=None)
print(f"engine quad fit: a = {ce2[0]:.3f} {ce2[1]:+.5f} v {ce2[2]:+.3e} v^2  resid rms={np.std(a_long[ms]-A2@ce2):.3f}")
print("high speed tail (full throttle, |ay|<1): v -> a")
for v0 in np.arange(66, 72, 0.5):
    mm = full & (np.abs(ay_c) < 1.0) & (v >= v0) & (v < v0 + 0.5)
    if mm.sum() > 2:
        print(f"   {v0:5.1f}-{v0+0.5:5.1f}: a={a_long[mm].mean():6.3f}  n={mm.sum()}")

def a_eng(vv):
    return ce[0] + ce[1] * vv

# drag vs ay
drag = a_eng(v) - a_long
mf = full & (v < 69.5)
print("\nDrag D = a_eng(v) - a_long at full throttle, binned by |ay_c| (centripetal), split by speed:")
print("  |ay| bin     all: mean  med   n    | v<45: mean n | 45-55: mean n | >55: mean n |  mean|beta|deg  mean tan(beta)*ay")
edges = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30, 32, 34, 40]
tab = []
for lo, hi in zip(edges[:-1], edges[1:]):
    mm = mf & (np.abs(ay_c) >= lo) & (np.abs(ay_c) < hi)
    if mm.sum() < 3:
        continue
    row = f"  {lo:2d}-{hi:2d}   {drag[mm].mean():7.2f} {np.median(drag[mm]):7.2f} {mm.sum():4d}  |"
    for vlo, vhi in ((0, 45), (45, 55), (55, 99)):
        m3 = mm & (v >= vlo) & (v < vhi)
        row += f" {drag[m3].mean():6.2f} {m3.sum():3d} |" if m3.sum() >= 3 else "    -    - |"
    row += f"   {np.degrees(np.mean(np.abs(beta[mm]))):5.2f}   {np.mean(np.abs(np.tan(beta[mm]) * ay_c[mm])):6.2f}"
    print(row)
    tab.append(((lo + hi) / 2, drag[mm].mean(), np.median(drag[mm]), mm.sum()))

# parametric fits
x = np.abs(ay_c[mf])
y = drag[mf]
for name, feats in (("k2*ay^2", [x**2]), ("k2*ay^2+k4*ay^4", [x**2, x**4]), ("k1*|ay|+k2*ay^2+k4*ay^4", [x, x**2, x**4])):
    Af = np.column_stack(feats)
    cf, *_ = np.linalg.lstsq(Af, y, rcond=None)
    print(f"fit D = {name}: coef={np.array2string(cf, precision=6)} resid rms={np.std(y-Af@cf):.3f}")

# PhysX-style tire fit: ay = mu*g*FBar(K), tan(alpha)=K/c, D = ay*tan(alpha)
def fbar(K):
    return np.minimum(1.0, K - K * K / 3.0 + K ** 3 / 27.0)
Kgrid = np.linspace(0, 3, 3001)
best = None
for mu_g in np.arange(30.0, 40.01, 0.5):
    for cc in np.arange(2.0, 8.01, 0.1):
        f = np.clip(x / mu_g, 0, 0.9999)
        K = np.interp(f, fbar(Kgrid), Kgrid)
        pred = x * K / cc
        e = np.sqrt(np.mean((y - pred) ** 2))
        if best is None or e < best[0]:
            best = (e, mu_g, cc)
print(f"PhysX tire-law fit: mu*g={best[1]:.1f} c={best[2]:.1f} rms={best[0]:.3f}")
mu_g, cc = best[1], best[2]
print("  law table: ay -> D, alpha(deg)")
for a in (5, 10, 15, 18, 20, 22, 25, 28, 30, 32, 34):
    f = min(a / mu_g, 0.9999)
    K = np.interp(f, fbar(Kgrid), Kgrid)
    print(f"    {a:2d} -> D={a*K/cc:6.2f}  alpha={np.degrees(np.arctan(K/cc)):5.1f}")

# beta-based check: is drag ~ ay * tan(|beta|)?
print(f"\ncorr(drag, |ay*tan(beta)|) = {np.corrcoef(y, np.abs(ay_c[mf]*np.tan(beta[mf])))[0,1]:.3f}")
Ab = np.column_stack([np.abs(ay_c[mf] * np.tan(beta[mf]))])
cb, *_ = np.linalg.lstsq(Ab, y, rcond=None)
print(f"fit D = k*|ay*tan(beta)|: k={cb[0]:.3f} rms={np.std(y-Ab@cb):.3f}")

# brake decel vs speed
fb = ok & (brk >= 0.99) & (np.roll(brk, 1) >= 0.99) & (np.roll(brk, -1) >= 0.99)
print(f"\nfull brake (no hb): decel mean={-a_long[fb&(hb<0.5)].mean():.2f} sd={a_long[fb&(hb<0.5)].std():.2f} n={np.sum(fb&(hb<0.5))}; by |ay|<5: {-a_long[fb&(hb<0.5)&(np.abs(ay_c)<5)].mean():.2f}, |ay|>=5: {-a_long[fb&(hb<0.5)&(np.abs(ay_c)>=5)].mean():.2f}")
fh = ok & (hb > 0.5)
print(f"handbrake ticks: {fh.sum()}  decel during hb ticks: {np.round(-a_long[fh][:40],1)}")
np.savez(sys.argv[3], ce=ce, mu_g=mu_g, cc=cc, tab=np.array(tab))
