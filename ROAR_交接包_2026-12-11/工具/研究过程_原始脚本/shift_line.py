"""shift_line.py <submission.py> <out.npz> "c0:c1:delta:rise:fall" ...
Moves the embedded raceline sideways, away from the wall on its 'l' side (delta>0) or 'r' side (delta<0), with a flat top between
raceline indices c0..c1 and raised-cosine ramps of `rise` points before and `fall` points after. Writes P, l_new, r_new for build_submission --line."""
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
d = np.zeros(M)
for spec in sys.argv[3:]:
    c0, c1, delta, rise, fall = spec.split(":"); c0 = int(c0); c1 = int(c1); delta = float(delta); rise = int(rise); fall = int(fall)
    w = np.zeros(M)
    for i in range(c0 - rise, c1 + fall + 1):
        if i < c0:
            x = 0.5 * (1 - np.cos(np.pi * (i - (c0 - rise)) / rise))
        elif i <= c1:
            x = 1.0
        else:
            x = 0.5 * (1 + np.cos(np.pi * (i - c1) / fall))
        w[i % M] = x
    d += delta * w
    print("shift %+.2f m over %d..%d (flat %d..%d): clearance on that side at flat top was %.2f..%.2f" % (
        delta, c0 - rise, c1 + fall, c0, c1, (l if delta > 0 else rc)[c0:c1 + 1].min(), (l if delta > 0 else rc)[c0:c1 + 1].max()))
P = r - d[:, None] * ln          # +delta moves away from the l-side wall
l_new = l + d; r_new = rc - d
tight = [(i, round(float(l[i]), 2), round(float(rc[i]), 2)) for i in range(M) if min(l[i], rc[i]) < 0.40]
runs = []
for i, a_, b_ in tight:
    if runs and i - runs[-1][1] <= 3:
        runs[-1][1] = i; runs[-1][2] = min(runs[-1][2], a_); runs[-1][3] = min(runs[-1][3], b_)
    else:
        runs.append([i, i, a_, b_])
print("original line: stretches with clearance < 0.40 m  [ci0, ci1, min l, min r]:", runs)
assert (r_new - rc)[np.abs(d) > 0].min() > -0.25
np.savez(sys.argv[2], P=P, l_new=l_new, r_new=r_new)
print("min clearances after shift: l %.2f r %.2f ; max |shift| %.2f" % (l_new.min(), r_new.min(), np.abs(d).max()))
