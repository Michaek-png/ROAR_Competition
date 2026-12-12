import os, sys, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from linelib import decode, frame, offsets
r0, l0, rc0 = decode("tests/base/submission.py"); ds0, tang0, tc0, ln0 = frame(r0)
ref = np.load("line_offsets.npz")
SECT = [("S6b 0-400", 0, 400), ("S1", 400, 640), ("S2", 640, 820), ("S3", 820, 1290), ("S4", 1290, 1850), ("S5", 1850, 2620), ("S6a", 2620, 2798)]
print("%-12s %9s %9s %7s | rms / max|offset| per zone: %s" % ("line", "T_cur", "T_opt", "gain", "  ".join("%-11s" % s[0] for s in SECT)))
out = {}
for f in sorted(glob.glob("o*.npz") + glob.glob("scp*.npz")):
    z = np.load(f, allow_pickle=True)
    if "P" not in z: continue
    P = z["P"]
    if len(P) != len(r0): 
        print(f, "M differs", len(P)); continue
    e = offsets(r0, ln0, tc0, P)
    out[f[:-4]] = e
    tc = float(z["T_cur"]) if "T_cur" in z else float("nan"); to = float(z["T_opt"]) if "T_opt" in z else float("nan")
    extra = ""
    if f == "o_k10.npz": extra = "  (vs sim-tested line_k10: max diff %.3f m)" % np.abs(e - ref["line_k10"]).max()
    print("%-12s %9.3f %9.3f %+7.3f | %s%s" % (f[:-4], tc, to, to - tc, "  ".join("%4.2f/%4.2f  " % (np.sqrt((e[a:b] ** 2).mean()), np.abs(e[a:b]).max()) for _, a, b in SECT), extra))
    print("%-12s min clearance of that line: l %.2f r %.2f ; args: %s" % ("", (l0 - e).min(), (rc0 + e).min(), str(z["args"]) if "args" in z else ""))
np.savez("line_offsets_all.npz", **out)
