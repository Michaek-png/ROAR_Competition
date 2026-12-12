"""apexstat.py <label>=<submission.py>:<telemetry glob>[,<glob>...] ...
Per apex zone: design clearance of the line and, over all passes of all runs, the reference-point wall room (min / p10 / median / max) and beta."""
import glob, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from linelib import decode
ZONES = [("str", 60, 360, "R"), ("C1a", 470, 500, "R"), ("C1b", 505, 525, "L"), ("C1c", 530, 545, "R"),
         ("C2a", 665, 690, "L"), ("C2b", 705, 730, "R"), ("C2c", 750, 780, "L"),
         ("C3a", 845, 875, "L"), ("C3b", 880, 905, "R"), ("C3c", 910, 945, "L"), ("C3d", 1040, 1070, "L"), ("C3e", 1080, 1110, "L"),
         ("C4a", 1355, 1375, "R"), ("C4b", 1405, 1425, "R"), ("C4c", 1437, 1457, "R"), ("C4d", 1478, 1498, "L"), ("C4e", 1518, 1538, "R"),
         ("C5a", 1925, 1945, "L"), ("C5b", 2150, 2175, "L"), ("C5c", 2245, 2265, "R"), ("C6a", 2715, 2735, "L"), ("C6b", 2742, 2760, "R")]
r0, l0, rc0 = decode("tests/base/submission.py")
for spec in sys.argv[1:]:
    label, rest = spec.split("=", 1); sub, globs = rest.split(":", 1)
    r, l, rc = decode(sub); M = len(r)
    seg = np.roll(r, -1, axis=0) - r; tang = seg / np.linalg.norm(seg, axis=1)[:, None]; nl = np.column_stack([-tang[:, 1], tang[:, 0]])
    files = sorted(sum([glob.glob(g) for g in globs.split(",")], []))
    acc = {z[0]: [] for z in ZONES}; nrun = 0; crashed = 0
    for f in files:
        t = np.load(f, allow_pickle=True); D = t["data"]; cols = [str(x) for x in t["cols"]]; c = {k: D[:, i] for i, k in enumerate(cols)}
        ci = c["ci"].astype(int) % M; pos = np.column_stack([c["x"], c["y"]]); ey = np.einsum("ij,ij->i", pos - r[ci], nl[ci])
        v = np.hypot(c["vx"], c["vy"]); vdir = np.arctan2(c["vy"], c["vx"]); beta = np.degrees((c["yaw"] - vdir + np.pi) % (2 * np.pi) - np.pi)
        lap = np.concatenate([[0], np.cumsum(np.diff(ci) < -M / 2)]); nrun += 1; crashed += int((c["impulse"] > 100).any())
        for name, a, b, side in ZONES:
            room = (l[ci] - ey) if side == "L" else (rc[ci] + ey)
            for lp in sorted(set(lap)):
                idx = np.where((lap == lp) & (ci >= a) & (ci <= b) & (v > 15))[0]
                if len(idx) < 3: continue
                k = idx[np.argmin(room[idx])]
                acc[name].append((room[k], beta[k], ci[k]))
    print("== %s: %d runs (%d with a crash)   zone | design clr (orig) | room min / p10 / median / max | beta at min | n" % (label, nrun, crashed))
    for name, a, b, side in ZONES:
        A = np.array(acc[name]);
        if len(A) == 0: continue
        dz = (l if side == "L" else rc)[a:b + 1].min(); d0 = (l0 if side == "L" else rc0)[a:b + 1].min(); k = int(np.argmin(A[:, 0]))
        flag = "  <-- variable" if A[:, 0].max() - A[:, 0].min() > 0.08 else ""
        print("  %-4s %4d-%4d %s | %.2f (%.2f) | %.2f / %.2f / %.2f / %.2f | b %+5.1f @%4d | %d%s" % (name, a, b, side, dz, d0, A[:, 0].min(), np.percentile(A[:, 0], 10), np.median(A[:, 0]), A[:, 0].max(), A[k, 1], int(A[k, 2]), len(A), flag))
