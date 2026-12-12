"""Validate the drag-aware lap model against the real flying lap (lap 2) on the same raceline."""
import sys
import numpy as np

sys.path.insert(0, sys.argv[4])
import phys

base = np.load(sys.argv[1])
tel = np.load(sys.argv[2], allow_pickle=True)
lap2 = np.load(sys.argv[3])
r, v_plan, kappa, ds = (base[k] for k in ("r", "v", "kappa", "ds"))
M = len(r)
kappa_sm = 0.25 * np.roll(kappa, 1) + 0.5 * kappa + 0.25 * np.roll(kappa, -1)

# actual lap-2 speed as a function of raceline index (mean of ticks at that index; interpolate gaps)
cc, vv = lap2["ci"], lap2["v"]
v_act = np.full(M, np.nan)
sums = np.zeros(M)
cnt = np.zeros(M)
np.add.at(sums, cc, vv)
np.add.at(cnt, cc, 1)
has = cnt > 0
v_act[has] = sums[has] / cnt[has]
idx = np.arange(M)
v_act = np.interp(idx, idx[has], v_act[has], period=M)
T_act = float(np.sum(2 * ds / (v_act + np.roll(v_act, -1))))
print(f"actual lap2 reconstructed from v(index): {T_act:.2f} s (true 103.25)")

def run(drag, ay_lim, a_brk, cap_plan=True, label=""):
    T, tr, cap = phys.lap_sim(ds[None], kappa_sm[None], drag, ay_lim=ay_lim, a_brk=a_brk, return_trace=True,
                              v_cap_extra=(v_plan[None] + 0.4) if cap_plan else None)
    err = tr[0] - v_act
    print(f"{label:46s} T={T[0]:7.2f}  dT={T[0]-T_act:+6.2f}  v err: mean={err.mean():+5.2f} rms={np.sqrt(np.mean(err**2)):.2f} p5={np.percentile(err,5):+.2f} p95={np.percentile(err,95):+.2f}")
    return T[0], tr[0], cap[0]

print("\nModel driven with the SAME plan cap (v <= v_plan+0.4, as the real controller does):")
for k2, k4 in ((0.0050, 8.4e-6), (0.0055, 7.5e-6), (0.0045, 9.5e-6), (0.0060, 8.0e-6), (0.0065, 9.0e-6), (0.0111, 0.0)):
    run(phys.Drag(k2, k4), 30.0, 16.9, label=f"drag k2={k2} k4={k4}")

# least-squares fit of (k2,k4) on the speed trace itself
best = None
for k2 in np.arange(0.003, 0.0091, 0.0005):
    for k4 in np.arange(0.0, 16.1e-6, 1.0e-6):
        T, tr, cap = phys.lap_sim(ds[None], kappa_sm[None], phys.Drag(k2, k4), ay_lim=30.0, a_brk=16.9, return_trace=True, v_cap_extra=v_plan[None] + 0.4)
        e = np.sqrt(np.mean((tr[0] - v_act) ** 2))
        if best is None or e < best[0]:
            best = (e, k2, k4, T[0])
print(f"\nbest trace fit: k2={best[1]:.4f} k4={best[2]:.2e} rms={best[0]:.3f} T={best[3]:.2f}")
drag = phys.Drag(best[1], best[2])
T, tr, cap = run(drag, 30.0, 16.9, label="best-fit drag, plan cap")
print("  D(ay) of best fit:", {a: round(float(drag(a)), 2) for a in (5, 10, 15, 20, 25, 28, 30)})

print("\nsector check (200 m): actual vs model time")
seg_a = 2 * ds / (v_act + np.roll(v_act, -1))
seg_m = 2 * ds / (tr + np.roll(tr, -1))
worst = 0
for b in range(28):
    sl = slice(b * 100, min(M, (b + 1) * 100))
    d = seg_m[sl].sum() - seg_a[sl].sum()
    worst = max(worst, abs(d))
    print(f"  {b:2d}: act {seg_a[sl].sum():5.2f}  model {seg_m[sl].sum():5.2f}  diff {d:+5.2f}   v_act[min]={v_act[sl].min():5.1f} v_model[min]={tr[sl].min():5.1f}")
print(f"worst sector abs diff {worst:.2f}s")
np.savez(sys.argv[5], k2=best[1], k4=best[2], v_act=v_act, v_model=tr, cap=cap)
