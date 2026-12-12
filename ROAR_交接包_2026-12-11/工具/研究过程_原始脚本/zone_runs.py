"""zone_runs.py <submission.py> <side> <ci0> <ci1> <telemetry>... : per run and lap, min room on <side> inside ci0..ci1 (+ beta, v, max contact impulse of the run)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from linelib import decode
r, l, rc = decode(sys.argv[1]); M = len(r); side = sys.argv[2]; a = int(sys.argv[3]); b = int(sys.argv[4])
seg = np.roll(r, -1, axis=0) - r; tang = seg / np.linalg.norm(seg, axis=1)[:, None]; nl = np.column_stack([-tang[:, 1], tang[:, 0]])
for f in sys.argv[5:]:
    t = np.load(f, allow_pickle=True); D = t["data"]; cols = [str(x) for x in t["cols"]]; c = {k: D[:, i] for i, k in enumerate(cols)}
    ci = c["ci"].astype(int) % M; pos = np.column_stack([c["x"], c["y"]]); ey = np.einsum("ij,ij->i", pos - r[ci], nl[ci])
    v = np.hypot(c["vx"], c["vy"]); vdir = np.arctan2(c["vy"], c["vx"]); beta = np.degrees((c["yaw"] - vdir + np.pi) % (2 * np.pi) - np.pi)
    room = (l[ci] - ey) if side == "L" else (rc[ci] + ey); lap = np.concatenate([[0], np.cumsum(np.diff(ci) < -M / 2)])
    out = []
    for lp in sorted(set(lap)):
        idx = np.where((lap == lp) & (ci >= a) & (ci <= b) & (v > 15))[0]
        if len(idx) < 3: continue
        k = idx[np.argmin(room[idx])]; out.append("L%d %.2f@%d b%+.0f v%.0f" % (lp + 1, room[k], ci[k], beta[k], v[k]))
    print("  %-44s %s | max impulse %.0f" % (f[-44:], "  ".join(out), float(c["impulse"].max())))
