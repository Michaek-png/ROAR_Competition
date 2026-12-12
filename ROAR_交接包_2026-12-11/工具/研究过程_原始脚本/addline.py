"""addline.py <name> <opt.npz> : register an optimiser output in line_offsets_all.npz under <name> (offsets relative to the original normals)."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from linelib import decode, frame, offsets
r0, l0, rc0 = decode("tests/base/submission.py"); ds0, tang0, tc0, ln0 = frame(r0)
z = np.load(sys.argv[2], allow_pickle=True)
e = offsets(r0, ln0, tc0, z["P"])
d = dict(np.load("line_offsets_all.npz")); d[sys.argv[1]] = e
np.savez("line_offsets_all.npz", **d)
print("%s: model T %.3f -> %.3f (%+.3f); max |offset| %.2f; min clearance l %.2f r %.2f" % (sys.argv[1], float(z["T_cur"]), float(z["T_opt"]), float(z["T_opt"]) - float(z["T_cur"]), np.abs(e).max(), (l0 - e).min(), (rc0 + e).min()))
