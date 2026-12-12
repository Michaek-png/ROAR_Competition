"""passes.py <submission.py> <telemetry.npz> : per-lap per-corner min wall margin, max |beta|, entry speed error -- for one run."""
import base64, re, sys, zlib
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
WIN = [("C1", 440, 560), ("C2", 670, 780), ("C3", 850, 1000), ("C4", 1330, 1480), ("C5", 1890, 2100), ("C6", 2665, 2790)]
tel = np.load(sys.argv[2], allow_pickle=True); D = tel["data"]; cols = list(tel["cols"]); c = {n: D[:, i] for i, n in enumerate(cols)}
ci = c["ci"].astype(int) % M; t = c["t"]
pos = np.column_stack([c["x"], c["y"]]); ey = np.einsum("ij,ij->i", pos - r[ci], ln[ci]); v = np.hypot(c["vx"], c["vy"])
room = np.minimum(l[ci] - ey, rc[ci] + ey)
vdir = np.arctan2(c["vy"], c["vx"]); beta = np.degrees((c["yaw"] - vdir + np.pi) % (2 * np.pi) - np.pi)
lm = [0.0] + list(tel["lap_marks"]) + [t[-1] + 1]
out = []
for lap in range(1, len(lm)):
    row = []
    for name, i0, i1 in WIN:
        k = np.flatnonzero((t >= lm[lap - 1]) & (t < lm[lap]) & (ci >= i0) & (ci < i1) & (v > 15))
        if len(k) < 5: row.append("   --        "); continue
        j = k[int(np.argmin(room[k]))]
        row.append("%+.2f@%d b%2.0f" % (room[j], ci[j], np.abs(beta[k]).max()))
    out.append("  L%d  " % lap + " | ".join(row))
print("       " + " | ".join("%-13s" % (w[0] + " margin@ci beta") for w in WIN))
print("\n".join(out))
