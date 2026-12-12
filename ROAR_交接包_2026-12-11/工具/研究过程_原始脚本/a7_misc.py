import sys
import numpy as np

base = np.load(sys.argv[1])
tel = np.load(sys.argv[2], allow_pickle=True)
r, v_plan, kappa, ds, l_clr, r_clr = (base[k] for k in ("r", "v", "kappa", "ds", "l_clr", "r_clr"))
M = len(r)
D = tel["data"]
cols = list(tel["cols"])
c = {n: D[:, i] for i, n in enumerate(cols)}
t = c["t"]
dt = 0.05
v = np.hypot(c["vx"], c["vy"])
ci = c["ci"].astype(int)
thr, brk, hb, steer, gear = c["throttle"], c["brake"], c["hand_brake"], c["steer"], c["gear"]
lap_marks = list(tel["lap_marks"])
a_long = np.gradient(v, dt)

print("=== launch ===")
for k in range(0, 80, 4):
    print(f"  t={t[k]:5.2f} v={v[k]:6.2f} gear={int(gear[k])} thr={thr[k]:.1f} a={a_long[k]:5.2f}")
k10 = np.argmax(v > 10)
print(f"time to 10 m/s: {t[k10]:.2f}s ; ideal from a=4.9-0.046v w/o delay: {(-1/0.04647)*np.log(1-0.04647*10/4.891):.2f}s")

print("\n=== brake events (all 3 laps) ===")
on = brk > 0
starts = np.where(on & ~np.roll(on, 1))[0]
ends = np.where(on & ~np.roll(on, -1))[0]
print(f"events: {len(starts)}")
durs = (ends - starts + 1)
print(f"duration (ticks) histogram: 1:{np.sum(durs==1)} 2:{np.sum(durs==2)} 3-5:{np.sum((durs>=3)&(durs<=5))} 6-10:{np.sum((durs>=6)&(durs<=10))} >10:{np.sum(durs>10)}")
m2 = (t >= lap_marks[0]) & (t < lap_marks[1])
print("lap-2 brake events: start idx(s[m]) dur[ticks] v_in -> v_out, peak brake, handbrake ticks, mean decel")
for s0, e0 in zip(starts, ends):
    if not m2[s0]:
        continue
    print(f"   s={ci[s0]*2:5d}m dur={e0-s0+1:3d} v {v[s0]:5.1f}->{v[min(e0+1,len(v)-1)]:5.1f}  peak brk={brk[s0:e0+1].max():.2f} hb={int(np.sum(hb[s0:e0+1]>0.5))}  mean decel={(v[s0]-v[min(e0+1,len(v)-1)])/((e0-s0+1)*dt):5.1f}")

print("\n=== brake ramp: decel in first ticks of long full-brake events ===")
for s0, e0 in zip(starts, ends):
    if e0 - s0 + 1 >= 8 and m2[s0]:
        print(f"   s={ci[s0]*2:5d}m brk cmd {np.round(brk[s0:s0+8],2)}  decel {np.round(-a_long[s0:s0+10],1)}")
print("\n=== throttle recovery after brake release: accel in ticks after long brake events (model accel at that v in brackets) ===")
for s0, e0 in zip(starts, ends):
    if e0 - s0 + 1 >= 8 and m2[s0]:
        k = e0 + 1
        print(f"   s={ci[k]*2:5d}m v={v[k]:5.1f} accel next ticks {np.round(a_long[k:k+10],1)}  steer {np.round(steer[k:k+10:3],2)}")

print("\n=== corners (local maxima of |kappa| with R<200m), lap 2 ===")
k_abs = np.abs(kappa)
ks = np.convolve(np.pad(k_abs, 5, mode="wrap"), np.ones(11) / 11, mode="valid")
pk = [i for i in range(M) if ks[i] == ks[max(0, i - 40):i + 41].max() and k_abs[i] > 0.005]
tt, vv, cc = t[m2], v[m2], ci[m2]
tang = (np.roll(r, -1, axis=0) - r) / ds[:, None]
left_n = np.column_stack([-tang[:, 1], tang[:, 0]])
pos = np.column_stack([c["x"], c["y"]])
e_y = np.einsum("ij,ij->i", pos - r[ci], left_n[ci])[m2]
print("  s[m]   R[m]  dir  v_plan(apex)  v_act(apex)  ay_act(apex)  v_min(+-100m)  min room L/R (+-60m)  e_y range")
for i in pk:
    mk = np.abs(((cc - i + M // 2) % M) - M // 2) <= 1
    mk2 = np.abs(((cc - i + M // 2) % M) - M // 2) <= 50
    mk3 = np.abs(((cc - i + M // 2) % M) - M // 2) <= 30
    if mk.sum() == 0:
        continue
    va = vv[mk].mean()
    rl = (l_clr[cc] - e_y)[mk3].min()
    rr = (r_clr[cc] + e_y)[mk3].min()
    print(f"  {i*2:5d} {1/k_abs[i]:6.1f}   {'L' if kappa[i]>0 else 'R'}    {v_plan[i]:6.1f}       {va:6.1f}       {va*va*k_abs[i]:6.1f}        {vv[mk2].min():6.1f}        {rl:5.2f} / {rr:5.2f}       {e_y[mk3].min():+.2f}..{e_y[mk3].max():+.2f}")

wpw = tel["wp_width"]
print(f"\nwaypoint lane_width: min={wpw.min():.2f} med={np.median(wpw):.2f} max={wpw.max():.2f}; corridor(l+r) median={np.median(l_clr+r_clr):.2f} (+2.16 car width = {np.median(l_clr+r_clr)+2.16:.2f})")
# is the raceline inside the nominal lane? distance from raceline to nearest centre waypoint
wp = tel["wp"][:, :2]
d = np.array([np.min(np.linalg.norm(wp - p, axis=1)) for p in r[::7]])
print(f"raceline distance from centre-line waypoints: med={np.median(d):.2f} p90={np.percentile(d,90):.2f} max={d.max():.2f}")
