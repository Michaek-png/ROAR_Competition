"""apex.py <submission.py> <telemetry.npz> [lo hi] : every local wall approach (room < 0.45) between raceline indices lo..hi, per lap:
ci, side, design clearance of the line there, actual room, beta, speed; plus any contact impulses."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from linelib import decode
r, l, rc = decode(sys.argv[1]); M = len(r)
seg = np.roll(r, -1, axis=0) - r; tang = seg / np.linalg.norm(seg, axis=1)[:, None]; nl = np.column_stack([-tang[:, 1], tang[:, 0]])
lo = int(sys.argv[3]) if len(sys.argv) > 3 else 0; hi = int(sys.argv[4]) if len(sys.argv) > 4 else M
t = np.load(sys.argv[2], allow_pickle=True); D = t["data"]; cols = [str(x) for x in t["cols"]]; c = {k: D[:, i] for i, k in enumerate(cols)}
ci = c["ci"].astype(int); pos = np.column_stack([c["x"], c["y"]]); ey = np.einsum("ij,ij->i", pos - r[ci], nl[ci])
v = np.hypot(c["vx"], c["vy"]); vdir = np.arctan2(c["vy"], c["vx"]); beta = np.degrees((c["yaw"] - vdir + np.pi) % (2 * np.pi) - np.pi); beta[v < 5] = 0
roomL = l[ci] - ey; roomR = rc[ci] + ey; room = np.minimum(roomL, roomR); side = np.where(roomL < roomR, "L", "R")
lapno = np.concatenate([[0], np.cumsum(np.diff(ci) < -M / 2)])
imp = c["impulse"]
res = {}
for lap in sorted(set(lapno)):
    idx = np.where((lapno == lap) & (ci >= lo) & (ci < hi) & (v > 20))[0]
    if len(idx) < 5: continue
    # local minima of room below 0.45, at least 12 points apart
    i = 0
    while i < len(idx):
        if room[idx[i]] < 0.45:
            j = i
            while j + 1 < len(idx) and room[idx[j + 1]] < 0.45 and ci[idx[j + 1]] - ci[idx[i]] < 60: j += 1
            k = idx[i:j + 1][np.argmin(room[idx[i:j + 1]])]
            key = int(round(ci[k] / 15.0))
            res.setdefault(key, []).append((lap + 1, int(ci[k]), side[k], float((l if side[k] == "L" else rc)[ci[k]]), float(room[k]), float(beta[k]), float(v[k])))
            i = j + 1
        else:
            i += 1
print("%s  (%d ticks)  contacts (impulse>0): %s" % (sys.argv[2], len(v), [(int(ci[k]), round(float(imp[k]))) for k in np.where(imp > 0)[0]][:8]))
for key in sorted(res):
    rows = res[key]
    print("  ci ~%4d side %s design clr %.2f | " % (rows[0][1], rows[0][2], rows[0][3]) + "  ".join("L%d room %.2f b%+5.1f v%2.0f" % (a, e, b_, vv) for a, _, _, _, e, b_, vv in rows))
