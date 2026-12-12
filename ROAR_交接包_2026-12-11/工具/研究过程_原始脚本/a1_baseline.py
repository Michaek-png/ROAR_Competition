import sys
import numpy as np

sys.path.insert(0, sys.argv[2])
import model as md

r, l_clr, r_clr, leftover = md.load_raceline(sys.argv[1])
g = md.geometry(r)
ds, kappa = g["ds"], g["kappa"]
M = len(r)
print(f"M={M} leftover_bytes={leftover} total_len={g['total_len']:.2f} m")
print(f"ds: min={ds.min():.3f} med={np.median(ds):.3f} max={ds.max():.3f}  (closing seg={ds[-1]:.3f})")
print(f"p0={r[0]}  spawn waypoint[0]~(-283.8, 391.7) dist={np.linalg.norm(r - np.array([-283.8, 391.7]), axis=1).min():.2f} at idx {int(np.argmin(np.linalg.norm(r - np.array([-283.8, 391.7]), axis=1)))}")
print(f"bbox x[{r[:,0].min():.1f},{r[:,0].max():.1f}] y[{r[:,1].min():.1f},{r[:,1].max():.1f}]")
print(f"kappa: max|k|={np.abs(kappa).max():.5f} (R_min={1/np.abs(kappa).max():.2f} m)")
for name, c in (("l_clr", l_clr), ("r_clr", r_clr)):
    print(f"{name}: min={c.min():.2f} p1={np.percentile(c,1):.2f} p5={np.percentile(c,5):.2f} p25={np.percentile(c,25):.2f} med={np.median(c):.2f} p75={np.percentile(c,75):.2f} max={c.max():.2f}")
w = l_clr + r_clr
print(f"corridor width l+r: min={w.min():.2f} p5={np.percentile(w,5):.2f} med={np.median(w):.2f} p95={np.percentile(w,95):.2f} max={w.max():.2f}")
mn = np.minimum(l_clr, r_clr)
for th in (0.05, 0.1, 0.2, 0.3, 0.5, 1.0):
    print(f"  share of lap (by distance) with min(l,r) <= {th:.2f} m: {100*ds[mn<=th].sum()/ds.sum():.1f}%")

v, tag, hb, v_lat = md.profile(kappa, ds, return_parts=True)
T = md.lap_time(v, ds)
st = md.seg_times(v, ds)
print(f"\nFLYING LAP (plan): {T:.3f} s   avg speed {g['total_len']/T:.2f} m/s")
i_start = int(np.argmin(np.linalg.norm(r - np.array([-283.8, 391.7]), axis=1)))
t3, marks = md.standing_start_time(kappa, ds, v, i_start, laps=3)
print(f"3 LAPS from standstill at idx {i_start} (plan): {t3:.3f} s  lap marks={['%.2f'%m for m in marks]}  -> laps {marks[0]:.2f}, {marks[1]-marks[0]:.2f}, {marks[2]-marks[1]:.2f}")
print("actual reported: 316.30 s")

at_vmax = v >= md.DEFAULTS["v_max"] - 0.05
lat_lim = (tag == 0) & ~at_vmax
brk = tag == 1
acc = tag == 2
print("\nTime / distance split of the flying lap by limiter:")
for name, mask in (("at v_max", at_vmax), ("lateral-limited (corner apex zones)", lat_lim), ("braking", brk & ~at_vmax), ("  of which handbrake zone", hb & brk), ("accelerating (engine-limited)", acc & ~at_vmax)):
    print(f"  {name:38s} t={st[mask].sum():7.2f} s ({100*st[mask].sum()/T:5.1f}%)  dist={ds[mask].sum():8.1f} m ({100*ds[mask].sum()/ds.sum():5.1f}%)")
print(f"v: min={v.min():.2f} max={v.max():.2f}")

# Sensitivities
base = dict()
def T_of(**kw):
    vv = md.profile(kappa, ds, kw)
    return md.lap_time(vv, ds)
print("\nSensitivity of flying-lap time (plan model):")
tests = [
    ("ay_max 30->31", dict(ay_max=31.0)),
    ("ay_max 30->32", dict(ay_max=32.0)),
    ("ay_max 30->33", dict(ay_max=33.0)),
    ("ay_max 30->29", dict(ay_max=29.0)),
    ("a_brake_turn 8->12", dict(a_brake_turn=12.0)),
    ("a_brake_turn 8->16.5", dict(a_brake_turn=16.5)),
    ("a_brake_straight 16.5->18", dict(a_brake_straight=18.0)),
    ("a_brake_straight 16.5->26", dict(a_brake_straight=26.0)),
    ("all brake caps = 26 (friction-circle)", dict(a_brake_straight=26.0, a_brake_turn=26.0)),
    ("no handbrake (hb cap 16.5)", dict(a_brake_hb=16.5)),
    ("hb_lead_pts 27->10", dict(hb_lead_pts=10)),
    ("accel +5%", dict(acc_scale=1.05)),
    ("accel +10%", dict(acc_scale=1.10)),
    ("accel lat coupling 0.85->0.5", dict(acc_lat_coupling=0.5)),
    ("accel lat coupling 0.85->0.0", dict(acc_lat_coupling=0.0)),
    ("v_max 71.56->73", dict(v_max=73.0)),
    ("v_max 71.56->75", dict(v_max=75.0)),
]
for name, kw in tests:
    Tn = T_of(**kw)
    print(f"  {name:42s} T={Tn:8.3f}  dT={Tn-T:+7.3f} s/lap  ({3*(Tn-T):+6.2f} s / 3 laps)")

np.savez(sys.argv[3], r=r, l_clr=l_clr, r_clr=r_clr, v=v, tag=tag, hb=hb, v_lat=v_lat, kappa=kappa, ds=ds)
