"""Braking-event dump. Usage: ev.py <telemetry.npz> <lap(1-based)> <ci_lo> <ci_hi> [every]"""
import sys
import numpy as np
b = np.load("base.npz"); r = b["r"]; kap = b["kappa"]; LC = b["l_clr"]; RC = b["r_clr"]
seg = np.roll(r, -1, axis=0) - r; ds = np.linalg.norm(seg, axis=1); tang = seg / ds[:, None]; nl = np.column_stack([-tang[:, 1], tang[:, 0]])
d = np.load(sys.argv[1], allow_pickle=True)
cols = list(d["cols"]); a = d["data"]; c = lambda n: a[:, cols.index(n)]
lap = int(sys.argv[2]); lo = int(sys.argv[3]); hi = int(sys.argv[4]); every = int(sys.argv[5]) if len(sys.argv) > 5 else 1
t = c("t"); ci = c("ci").astype(int); lm = [0.0] + list(d["lap_marks"]) + [t[-1] + 1]
m = np.where((t >= lm[lap - 1]) & (t < lm[lap]) & (ci >= lo) & (ci <= hi))[0]
for q in m[::every]:
    pos = np.array([c("x")[q], c("y")[q]])
    frac = np.dot(pos - r[ci[q]], tang[ci[q]]) / ds[ci[q]]
    ey = np.dot(pos - (r[ci[q]] + frac * seg[ci[q]]), nl[ci[q]])
    sp = np.hypot(c("vx")[q], c("vy")[q])
    vdir = np.arctan2(c("vy")[q], c("vx")[q]); beta = np.degrees((c("yaw")[q] - vdir + np.pi) % (2*np.pi) - np.pi)
    print("%.2f %7.2f v=%6.2f vt=%6.2f th=%.0f br=%.2f hb=%.0f g=%2d st=%+.3f ey=%+.3f beta=%+6.2f wz=%+7.2f k=%+.4f l=%.2f r=%.2f" % (
        t[q], ci[q] + frac, sp, c("v_target")[q], c("throttle")[q], c("brake")[q], c("hand_brake")[q], c("gear")[q], c("steer")[q], ey, beta, c("wz")[q], kap[ci[q]], LC[ci[q]], RC[ci[q]]))
