"""delay_scan.py <glob...> : find brake onsets (throttle 1 -> 0 at speed) and classify the vehicle's first-tick response.
Normal: speed starts dropping on the tick right after the command. Late: one extra tick with no response."""
import glob, sys
import numpy as np
files = []
for a in sys.argv[1:]:
    files += sorted(glob.glob(a))
tot = late = 0; per_corner = {}; late_list = []
CORN = [(430, 470, "C1"), (660, 700, "C2"), (840, 880, "C3"), (1320, 1360, "C4"), (1880, 1920, "C5"), (2650, 2690, "C6")]
for p in files:
    d = np.load(p, allow_pickle=True); cols = list(d["cols"]); a = d["data"]; c = lambda n: a[:, cols.index(n)]
    t = c("t"); th = c("throttle"); v = np.hypot(c("vx"), c("vy")); ci = c("ci").astype(int); imp = c("impulse")
    lm = list(d["lap_marks"])
    # onset: throttle was 1 for the 6 previous ticks, now 0, speed > 45
    for q in range(8, len(t) - 4):
        if th[q] == 0 and np.all(th[q - 6:q] == 1) and v[q] > 45:
            name = next((n for lo, hi, n in CORN if lo <= ci[q] <= hi), None)
            if name is None: continue
            dv1 = v[q + 1] - v[q]; dv2 = v[q + 2] - v[q + 1]; dv0 = v[q] - v[q - 1]
            # normal acceleration before onset is ~ +0.0..+0.08 per tick; after onset first tick loses ~0.02-0.03 relative
            is_late = (dv1 - dv0) > -0.008   # no change in the first tick
            tot += 1; per_corner.setdefault(name, [0, 0]); per_corner[name][0] += 1
            if is_late:
                late += 1; per_corner[name][1] += 1
                lap = 1 + sum(1 for m in lm if t[q] >= m)
                crashed_after = bool(np.any(imp[q:q + 120] > 100)) or (q + 120 >= len(t) and not np.isfinite(float(d["elapsed"])))
                late_list.append((p.replace("\\", "/").split("tests/")[-1], name, lap, float(t[q]), float(dv0), float(dv1), float(dv2), crashed_after))
print(f"{len(files)} files, {tot} brake onsets, late responses: {late} ({100.0*late/max(tot,1):.2f}%)")
print("per corner [onsets, late]:", per_corner)
for x in late_list:
    print("  LATE %-34s %s lap %d t=%.2f dv0=%+.3f dv1=%+.3f dv2=%+.3f  run_ended_within_6s=%s" % x)
