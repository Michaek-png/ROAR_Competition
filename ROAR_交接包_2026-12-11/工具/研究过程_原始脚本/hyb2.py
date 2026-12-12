"""hyb2.py <out.npz> src:i0:i1:ramp [src:i0:i1:ramp ...] [--scale f]
Hybrid raceline: original line + (lateral offsets of line `src` relative to the original) inside raceline index window i0..i1,
raised-cosine ramps of `ramp` points on both sides. `src` is a key of line_offsets_all.npz (o_k10, o_a28, ...).
Different windows may use different sources. Writes P, l_new, r_new for build_submission --line."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from linelib import decode, frame
here = os.path.dirname(os.path.abspath(__file__))
r0, l0, rc0 = decode(os.path.join(here, "tests/base/submission.py")); ds0, tang0, tc0, ln0 = frame(r0)
E = np.load(os.path.join(here, "line_offsets_all.npz"))
M = len(r0); d = np.zeros(M)
for spec in sys.argv[2:]:
    src, i0, i1, ramp = spec.split(":"); i0 = int(i0); i1 = int(i1); ramp = int(ramp)
    f = 1.0
    if "*" in src: src, f = src.split("*"); f = float(f)
    e = E[src] * f; w = np.zeros(M)
    for i in range(i0 - ramp, i1 + ramp + 1):
        if i < i0: x = 0.5 * (1 - np.cos(np.pi * (i - (i0 - ramp)) / ramp))
        elif i <= i1: x = 1.0
        else: x = 0.5 * (1 + np.cos(np.pi * (i - i1) / ramp))
        w[i % M] = max(w[i % M], x)
    d += w * e
P = r0 + d[:, None] * ln0
l_new = l0 - d; r_new = rc0 + d
np.savez(sys.argv[1], P=P, l_new=l_new, r_new=r_new, d=d)
print("hybrid %s: max |offset| %.2f m; min clearance l %.2f r %.2f" % (" ".join(sys.argv[2:]), np.abs(d).max(), l_new.min(), r_new.min()))
