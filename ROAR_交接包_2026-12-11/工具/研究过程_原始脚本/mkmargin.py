"""mkmargin.py <out.npy> <default> i0:i1:margin [...]  -> per-index wall margin for a10_opt.py (later specs override earlier ones; 99 = frozen)"""
import sys
import numpy as np
M = 2798
m = np.full(M, float(sys.argv[2]))
for spec in sys.argv[3:]:
    i0, i1, v = spec.split(":"); i0 = int(i0); i1 = int(i1)
    for i in range(i0, i1 + 1):
        m[i % M] = float(v)
np.save(sys.argv[1], m)
print("margin profile:", sys.argv[2], sys.argv[3:], "| frozen points:", int((m >= 50).sum()))
