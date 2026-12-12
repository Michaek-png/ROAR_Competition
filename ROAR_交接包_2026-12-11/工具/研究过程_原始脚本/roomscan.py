"""roomscan.py <submission.py> <telemetry.npz>... : the places of smallest wall room over the whole lap (not only the 6 corners)."""
import base64, re, sys, zlib, glob
import numpy as np
src = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"_MONZA_RACELINE_B64 = \((.*?)\n\)", src, re.S)
raw = zlib.decompress(base64.b64decode("".join(re.findall(r'"([^"]*)"', m.group(1)))))
M = int(np.frombuffer(raw[:4], dtype="<u4")[0]); p0 = np.frombuffer(raw[4:20], dtype="<f8"); off = 20
dq = np.frombuffer(raw[off:off + (M - 1) * 4], dtype="<i2").reshape(-1, 2).astype(float); off += (M - 1) * 4
l = np.frombuffer(raw[off:off + M * 2], dtype="<u2") / 100.0; off += M * 2
rc = np.frombuffer(raw[off:off + M * 2], dtype="<u2") / 100.0
r = np.vstack([p0, p0 + np.cumsum(dq, axis=0) / 2000.0])
seg = np.roll(r, -1, axis=0) - r; ds = np.linalg.norm(seg, axis=1); tang = seg / ds[:, None]
ln = np.column_stack([-tang[:, 1], tang[:, 0]])
best = {}
files = [f for a in sys.argv[2:] for f in sorted(glob.glob(a))]
for p in files:
    tel = np.load(p, allow_pickle=True); D = tel["data"]; cols = list(tel["cols"]); c = {n: D[:, i] for i, n in enumerate(cols)}
    ci = c["ci"].astype(int) % M; pos = np.column_stack([c["x"], c["y"]]); ey = np.einsum("ij,ij->i", pos - r[ci], ln[ci])
    v = np.hypot(c["vx"], c["vy"]); vdir = np.arctan2(c["vy"], c["vx"]); beta = np.degrees((c["yaw"] - vdir + np.pi) % (2 * np.pi) - np.pi)
    room = np.minimum(l[ci] - ey, rc[ci] + ey)
    for q in np.flatnonzero((v > 20) & (room < 0.30)):
        b = int(ci[q] // 40)
        if b not in best or room[q] < best[b][0]:
            best[b] = (float(room[q]), int(ci[q]), float(ey[q]), float(beta[q]), float(v[q]), "L" if l[ci[q]] - ey[q] < rc[ci[q]] + ey[q] else "R")
print("%d runs; zones (40-point bins) where wall room < 0.30 at speed, smallest first:" % len(files))
for b, x in sorted(best.items(), key=lambda kv: kv[1][0])[:14]:
    print("   room %+.3f at ci %4d side %s  e_y %+.2f  beta %+5.1f deg  v %.0f" % (x[0], x[1], x[5], x[2], x[3], x[4]))
