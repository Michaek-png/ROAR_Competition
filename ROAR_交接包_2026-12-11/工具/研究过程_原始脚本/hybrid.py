"""hybrid.py <orig submission.py> <other-line submission.py> <out.npz> i0:i1:ramp [i0:i1:ramp ...]
Takes the other line's lateral offsets (relative to the original line's normals) inside the given raceline index windows
(raised-cosine ramps of `ramp` points on both sides), keeps the original line elsewhere. Writes P, l_new, r_new for build_submission --line."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from linelib import decode, frame, offsets
r0, l0, rc0 = decode(sys.argv[1]); ds0, tang0, tc0, ln0 = frame(r0)
rn, _, _ = decode(sys.argv[2])
e = offsets(r0, ln0, tc0, rn)
M = len(r0); w = np.zeros(M)
for spec in sys.argv[4:]:
    i0, i1, ramp = [int(x) for x in spec.split(":")]
    for i in range(i0 - ramp, i1 + ramp + 1):
        if i < i0: x = 0.5 * (1 - np.cos(np.pi * (i - (i0 - ramp)) / ramp))
        elif i <= i1: x = 1.0
        else: x = 0.5 * (1 + np.cos(np.pi * (i - i1) / ramp))
        w[i % M] = max(w[i % M], x)
d = w * e
P = r0 + d[:, None] * ln0
l_new = l0 - d; r_new = rc0 + d
np.savez(sys.argv[3], P=P, l_new=l_new, r_new=r_new)
print("hybrid: windows %s; max |offset| used %.2f m; min clearance l %.2f r %.2f" % (sys.argv[4:], np.abs(d).max(), l_new.min(), r_new.min()))
