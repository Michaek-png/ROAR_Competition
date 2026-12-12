"""Offline equivalence check of two submission files' precomputed track models.
usage: equiv.py <file A> <file B> [drop N waypoints -> forces the non-Monza fallback branch]"""
import importlib.util
import sys

import numpy as np
import carla
import roar_py_carla


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


client = carla.Client("127.0.0.1", 2000)
client.set_timeout(15.0)
world = roar_py_carla.RoarPyCarlaInstance(client).world
wps = list(world.maneuverable_waypoints)
drop = int(sys.argv[3]) if len(sys.argv) > 3 else 0
if drop:
    wps = wps[:-drop]
A = load(sys.argv[1], "sub_a").RoarCompetitionSolution(wps, None)
B = load(sys.argv[2], "sub_b").RoarCompetitionSolution(wps, None)
va, vb = vars(A), vars(B)
same, diff, only_a, only_b = [], [], [], []
for k in sorted(set(va) | set(vb)):
    if k == "maneuverable_waypoints":
        continue
    if k not in va:
        only_b.append(k); continue
    if k not in vb:
        only_a.append(k); continue
    x, y = va[k], vb[k]
    try:
        if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
            ok = np.asarray(x).shape == np.asarray(y).shape and bool(np.array_equal(np.asarray(x), np.asarray(y)))
        elif isinstance(x, (list, tuple)) and x and isinstance(x[0], np.ndarray):
            ok = len(x) == len(y) and all(np.array_equal(p, q) for p, q in zip(x, y))
        else:
            ok = x == y
            if not isinstance(ok, bool):
                ok = bool(np.all(ok))
    except Exception as e:  # noqa: BLE001
        ok = False
    (same if ok else diff).append(k)
print("waypoints used: %d  -> %s branch (M=%d / %d)" % (len(wps), "Monza raceline" if A.M == 2798 else "fallback", A.M, B.M))
print("identical attributes: %d" % len(same))
print("DIFFERENT:", diff)
for k in diff:
    x, y = va[k], vb[k]
    if isinstance(x, np.ndarray):
        print("   %s: max abs diff %.3g" % (k, float(np.max(np.abs(x - y))) if x.shape == y.shape else float("nan")))
    else:
        print("   %s: %r | %r" % (k, x, y))
print("only in A:", only_a)
print("only in B:", only_b)
if "look_arr" in vb:
    print("B look_arr unique values:", np.unique(vb["look_arr"]))
