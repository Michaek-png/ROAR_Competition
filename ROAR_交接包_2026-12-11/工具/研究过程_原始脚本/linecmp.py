import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sys
import numpy as np
from linelib import decode, frame, curvature, offsets
r0, l0, rc0 = decode("tests/base/submission.py"); ds0, tang0, tc0, ln0 = frame(r0); k0 = curvature(r0)
print("original: M=%d length %.1f m, min clearance l %.2f r %.2f" % (len(r0), ds0.sum(), l0.min(), rc0.min()))
E = {}
for name in sys.argv[1:]:
    rn, ln_, rcn = decode("tests/%s/submission.py" % name); dsn = np.linalg.norm(np.roll(rn, -1, axis=0) - rn, axis=1)
    e = offsets(r0, ln0, tc0, rn); E[name] = e
    print("%s: M=%d length %.1f m (%.1f vs original), max |offset| %.2f m, offset leaves the original clearance corridor at %d points (min l-e %.2f, min r+e %.2f)" % (
        name, len(rn), dsn.sum(), dsn.sum() - ds0.sum(), np.abs(e).max(), int(((l0 - e < 0.2) | (rc0 + e < 0.2)).sum()), (l0 - e).min(), (rc0 + e).min()))
names = list(E)
print("\nbins of 50 pts:  ci   kappa0(1/m)  clr l/r      " + "   ".join("%8s" % n for n in names) + "   (mean lateral offset, m; + = left)")
for a in range(0, len(r0), 50):
    b = min(a + 50, len(r0)); kk = k0[a:b]
    print("            %5d   %+.4f    %.2f/%.2f    " % (a, kk[np.argmax(np.abs(kk))], l0[a:b].min(), rc0[a:b].min()) + "   ".join("%+8.2f" % E[n][a:b].mean() for n in names))
np.savez("line_offsets.npz", **{n: E[n] for n in names})
