import sys
import numpy as np

base = np.load(sys.argv[1])
tel = np.load(sys.argv[2], allow_pickle=True)
r, v_plan, tag, kappa, ds, l_clr, r_clr = (base[k] for k in ("r", "v", "tag", "kappa", "ds", "l_clr", "r_clr"))
M = len(r)
D = tel["data"]
cols = list(tel["cols"])
c = {n: D[:, i] for i, n in enumerate(cols)}
lap_marks = list(tel["lap_marks"])
t = c["t"]
v = np.hypot(c["vx"], c["vy"])
ci = c["ci"].astype(int)
print(f"ticks={len(t)} elapsed={float(tel['elapsed']):.2f} lap_marks={lap_marks}")
print(f"gear values seen: {sorted(set(c['gear'].astype(int)))}  first tick with gear>=1: t={t[np.argmax(c['gear']>=1)]:.2f}")
print(f"first 30 ticks: v={np.round(v[:30:3],2)} thr={c['throttle'][:30:3]} gear={c['gear'][:30:3]}")

# lateral offset from raceline (exact projection on segment ci)
tang = (np.roll(r, -1, axis=0) - r) / ds[:, None]
left_n = np.column_stack([-tang[:, 1], tang[:, 0]])
pos = np.column_stack([c["x"], c["y"]])
e_y = np.einsum("ij,ij->i", pos - r[ci], left_n[ci])
s_along = np.einsum("ij,ij->i", pos - r[ci], tang[ci])

# flying lap 2
m2 = (t >= lap_marks[0]) & (t < lap_marks[1])
print(f"\n=== Flying lap 2: {lap_marks[1]-lap_marks[0]:.2f} s  (plan 95.41) ===")
tt, vv, cc = t[m2], v[m2], ci[m2]
thr, brk, hb, steer = c["throttle"][m2], c["brake"][m2], c["hand_brake"][m2], c["steer"][m2]
dt = 0.05
print(f"time share: throttle=1 {100*np.mean(thr>0.99):.1f}%  brake>0 {100*np.mean(brk>0):.1f}%  brake>=0.99 {100*np.mean(brk>=0.99):.1f}%  handbrake {100*np.mean(hb>0.5):.1f}% ({np.sum(hb>0.5)*dt:.2f}s)")
verr = vv - v_plan[cc]
print(f"v - v_plan[ci]: mean={verr.mean():.2f} p5={np.percentile(verr,5):.2f} p25={np.percentile(verr,25):.2f} med={np.median(verr):.2f} p75={np.percentile(verr,75):.2f} p95={np.percentile(verr,95):.2f} max={verr.max():.2f}")
print(f"max speed reached: {vv.max():.2f}  time at v>=71.0: {np.sum(vv>=71.0)*dt:.2f}s (plan 11.07s at vmax)")
ey2 = e_y[m2]
print(f"e_y (m): mean={ey2.mean():+.3f} rms={np.sqrt(np.mean(ey2**2)):.3f} p1={np.percentile(ey2,1):+.3f} p99={np.percentile(ey2,99):+.3f} min={ey2.min():+.3f} max={ey2.max():+.3f}")
room_l = l_clr[cc] - ey2
room_r = r_clr[cc] + ey2
print(f"actual wall room: left min={room_l.min():.3f} right min={room_r.min():.3f}; ticks with room<0.15: {np.sum(np.minimum(room_l,room_r)<0.15)}  <0.10: {np.sum(np.minimum(room_l,room_r)<0.10)}")

# time loss along the lap: actual time per raceline index vs plan
seg_plan = 2.0 * ds / (v_plan + np.roll(v_plan, -1))
t_act_idx = np.zeros(M)
np.add.at(t_act_idx, cc, dt)
# smooth into 28 bins of 100 points (200 m)
nb = 28
print("\nTime loss by 200 m sector (actual - plan), with mean plan speed / actual speed, and dominant mode:")
print(" sector  s[m]   plan_t  act_t   loss   v_plan  v_act   thr%  brk%  |ay|mean  kappa_max(R)")
ay_lat = vv * c["wz"][m2] * np.pi / 180.0
tot_loss = 0
rows = []
for b in range(nb):
    i0, i1 = b * 100, min(M, (b + 1) * 100)
    idx = np.arange(i0, i1)
    mk = (cc >= i0) & (cc < i1)
    pt = seg_plan[idx].sum()
    at = t_act_idx[idx].sum()
    tot_loss += at - pt
    kmax = np.abs(kappa[idx]).max()
    rows.append((b, i0 * 2, pt, at, at - pt))
    print(f"  {b:3d}  {i0*2:5d}  {pt:6.2f}  {at:6.2f}  {at-pt:+6.2f}  {ds[idx].sum()/pt:6.1f}  {ds[idx].sum()/max(at,1e-9):6.1f}  {100*np.mean(thr[mk]>0.99):5.0f} {100*np.mean(brk[mk]>0):5.0f}  {np.mean(np.abs(ay_lat[mk])):7.1f}   {kmax:.4f} ({1/max(kmax,1e-9):.0f}m)")
print(f"total loss {tot_loss:+.2f}s")

# Longitudinal acceleration actually achieved at full throttle
a_long = np.gradient(vv, dt)
full = (thr > 0.99) & (np.roll(thr, 1) > 0.99) & (np.roll(thr, -1) > 0.99) & (np.roll(thr, 2) > 0.99) & (np.roll(thr, -2) > 0.99)
ay_abs = np.abs(ay_lat)
print("\nMeasured full-throttle acceleration (m/s^2) vs speed, by lateral-g bucket; model = 4.55-0.0405v")
print("   v bin      model   |ay|<2      2-8      8-15     15-22    22-30    >30    (n)")
for v0 in range(30, 72, 4):
    mv = full & (vv >= v0) & (vv < v0 + 4)
    line = f"  {v0:2d}-{v0+4:2d}    {4.55-0.0405*(v0+2):6.2f} "
    ns = []
    for lo, hi in ((0, 2), (2, 8), (8, 15), (15, 22), (22, 30), (30, 99)):
        mm = mv & (ay_abs >= lo) & (ay_abs < hi)
        ns.append(int(mm.sum()))
        line += f"  {np.mean(a_long[mm]):6.2f} " if mm.sum() >= 3 else "     -   "
    print(line, ns)

# straight-line fit
ms = full & (ay_abs < 1.5) & (vv > 20)
A = np.column_stack([np.ones(ms.sum()), vv[ms], vv[ms] ** 2])
coef, *_ = np.linalg.lstsq(A, a_long[ms], rcond=None)
print(f"straight-line fit a = {coef[0]:.3f} + {coef[1]:.5f} v + {coef[2]:.3e} v^2   (n={ms.sum()})")
A1 = A[:, :2]
coef1, *_ = np.linalg.lstsq(A1, a_long[ms], rcond=None)
print(f"linear fit a = {coef1[0]:.3f} + {coef1[1]:.5f} v")

# Lateral g actually used
print(f"\n|ay| = v*yaw_rate: p50={np.percentile(ay_abs,50):.1f} p90={np.percentile(ay_abs,90):.1f} p99={np.percentile(ay_abs,99):.1f} max={ay_abs.max():.1f}")
beta = np.arctan2(c["vy"][m2], c["vx"][m2]) - c["yaw"][m2]
beta = (beta + np.pi) % (2 * np.pi) - np.pi
print(f"|beta| deg: p50={np.degrees(np.percentile(np.abs(beta),50)):.2f} p90={np.degrees(np.percentile(np.abs(beta),90)):.2f} p99={np.degrees(np.percentile(np.abs(beta),99)):.2f} max={np.degrees(np.abs(beta).max()):.2f}")

# braking performance
bz = (brk >= 0.99) & (np.roll(brk, 1) >= 0.99) & (np.roll(brk, -1) >= 0.99)
print(f"\nfull-brake decel: no handbrake mean={-np.mean(a_long[bz & (hb<0.5)]):.1f} (n={np.sum(bz&(hb<0.5))}), with handbrake mean={-np.mean(a_long[bz & (hb>0.5)]) if np.sum(bz&(hb>0.5)) else float('nan'):.1f} (n={np.sum(bz&(hb>0.5))})")
pb = (brk > 0) & (brk < 0.99)
print(f"partial brake ticks: {pb.sum()} ({pb.sum()*dt:.2f}s), mean brake={brk[pb].mean() if pb.sum() else 0:.2f}")

np.savez(sys.argv[3], t=tt, v=vv, ci=cc, thr=thr, brk=brk, hb=hb, steer=steer, e_y=ey2, a_long=a_long, ay=ay_lat, beta=beta)
