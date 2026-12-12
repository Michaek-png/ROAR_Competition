"""Per-frame HUD data for the watch video and the comparison chart.
usage: watch_prep.py <new_telemetry.npz> <new_run.log> <orig_telemetry.npz> <base.npz> <out.npz>"""
import re
import sys

import numpy as np

f_new, f_log, f_orig, f_base, out = sys.argv[1:6]


def load(f):
    d = np.load(f)
    cols = [str(c) for c in d["cols"]]
    a = d["data"]
    g = lambda n: a[:, cols.index(n)]  # noqa: E731
    return dict(t=g("t") - g("t")[0], xy=np.stack([g("x"), g("y")], 1), v=np.hypot(g("vx"), g("vy")), thr=g("throttle"),
                brk=g("brake"), hb=g("hand_brake"), imp=g("impulse"), ci=g("ci"), wp=d["wp"][:, :2],
                elapsed=float(d["elapsed"]), lap_marks=d["lap_marks"] if "lap_marks" in d.files else None)


def progress(xy, wp):
    """Unwrapped arc-length progress (m) along the closed centre line, measured from the first sample."""
    seg = np.roll(wp, -1, axis=0) - wp
    sl = np.hypot(seg[:, 0], seg[:, 1])
    S = np.concatenate([[0.0], np.cumsum(sl)])
    L, N = S[-1], len(wp)
    i = int(np.argmin(np.hypot(wp[:, 0] - xy[0, 0], wp[:, 1] - xy[0, 1])))
    res = np.empty(len(xy))
    laps, prev = 0, None
    for k in range(len(xy)):
        p = xy[k]
        best = None
        for j in range(i - 6, i + 14):
            jj = j % N
            u = min(1.0, max(0.0, ((p[0] - wp[jj, 0]) * seg[jj, 0] + (p[1] - wp[jj, 1]) * seg[jj, 1]) / (sl[jj] ** 2)))
            dx, dy = p[0] - wp[jj, 0] - u * seg[jj, 0], p[1] - wp[jj, 1] - u * seg[jj, 1]
            dist = dx * dx + dy * dy
            if best is None or dist < best[0]:
                best = (dist, jj, u)
        _, i, u = best
        s = S[i] + u * sl[i]
        if prev is not None:
            if s < prev - L / 2:
                laps += 1
            elif s > prev + L / 2:
                laps -= 1
        prev = s
        res[k] = laps * L + s
    return res - res[0], L, S


new, orig = load(f_new), load(f_orig)
wp = new["wp"]
assert np.allclose(wp, orig["wp"])
p_new, L, S = progress(new["xy"], wp)
p_orig, _, _ = progress(orig["xy"], wp)
n = len(p_new)

idx = [int(m.group(1)) for m in re.finditer(r"^reach waypoints (\d+) at", open(f_log).read(), re.M)]
n_wp = len(wp)
marks = np.array([0.05 * next(k for k, v in enumerate(idx) if v >= n_wp * j) for j in (1, 2)])
marks_orig = np.asarray(orig["lap_marks"], dtype=float)

pm_orig = np.maximum.accumulate(p_orig)
pm_new = np.maximum.accumulate(p_new)
t_orig_at = np.interp(p_new, pm_orig, orig["t"])          # when the original reached where the new car is now
gap_t = t_orig_at - new["t"]
gap_m = p_new - p_orig[:n]
lap = 1 + (new["t"][:, None] >= marks[None, :]).sum(1)

b = np.load(f_base)
r = b["r"]
corner_idx = [510, 715, 890, 1415, 1935, 2740]
sector_idx = [400, 640, 820, 1290, 1850, 2620]


def s_of(pt):
    d = np.hypot(wp[:, 0] - pt[0], wp[:, 1] - pt[1])
    return float(S[int(np.argmin(d))])


s0 = s_of(new["xy"][0])
sector_s = np.array([(s_of(r[i]) - s0) % L for i in sector_idx])   # lap distance (from the start position) of each sector start
corner_s = np.array([(s_of(r[i]) - s0) % L for i in corner_idx])

laps_new = np.diff(np.concatenate([[0.0], marks, [new["elapsed"]]]))
laps_orig = np.diff(np.concatenate([[0.0], marks_orig, [orig["elapsed"]]]))
print("centre line %.1f m; frames %d; new elapsed %.2f laps %s; orig elapsed %.2f laps %s" % (
    L, n, new["elapsed"], np.round(laps_new, 2), orig["elapsed"], np.round(laps_orig, 2)))
print("progress at finish: new %.1f orig %.1f (3 laps = %.1f)" % (p_new[-1], p_orig[-1], 3 * L))
print("gap at last frame: %.2f s, %.0f m; max impulse new %.1f orig %.1f" % (gap_t[-1], gap_m[-1], new["imp"].max(), orig["imp"].max()))
for q in (200, 1000, 2100, 3000, 4200, 5200, 6272):
    print("  frame %4d t=%6.2f lap %d v=%5.1f km/h gap %.2f s %.0f m" % (q, new["t"][q], lap[q], new["v"][q] * 3.6, gap_t[q], gap_m[q]))
print("sector starts (lap distance m):", np.round(sector_s, 0), "corner label s:", np.round(corner_s, 0))

np.savez(out, t=new["t"], kmh=new["v"] * 3.6, thr=new["thr"], brk=new["brk"], hb=new["hb"], xy=new["xy"], gxy=orig["xy"][:n],
         gap_t=gap_t, gap_m=gap_m, lap=lap, p_new=p_new, p_orig=p_orig, t_orig=orig["t"], kmh_orig=orig["v"] * 3.6,
         xy_orig=orig["xy"], L=L, marks=marks, marks_orig=marks_orig, elapsed=new["elapsed"], elapsed_orig=orig["elapsed"],
         laps_new=laps_new, laps_orig=laps_orig, wp=wp, corners=r[corner_idx], sector_s=sector_s, corner_s=corner_s,
         max_imp=new["imp"].max(), s0=s0, S=S)
