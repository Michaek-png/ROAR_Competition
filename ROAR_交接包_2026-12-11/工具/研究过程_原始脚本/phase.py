"""Corner-1 entry phase study. Usage: phase.py <base.npz> <label=telemetry.npz> ..."""
import sys
import numpy as np
b = np.load(sys.argv[1]); r = b["r"]
seg = np.roll(r, -1, axis=0) - r; ds = np.linalg.norm(seg, axis=1); tang = seg / ds[:, None]; nl = np.column_stack([-tang[:, 1], tang[:, 0]])
print("%-16s %-4s %-9s %-7s %-6s %-5s %-8s %-8s %-9s %-8s %s" % ("run", "lap", "onset_s", "br0", "hbtick", "v0", "ey_max", "ey_min", "beta_max", "wz_min", "result"))
for spec in sys.argv[2:]:
    label, path = spec.split("=", 1)
    d = np.load(path, allow_pickle=True)
    cols = list(d["cols"]); a = d["data"]; c = lambda n: a[:, cols.index(n)]
    t = c("t"); ci = c("ci").astype(int); th = c("throttle"); br = c("brake"); hb = c("hand_brake"); imp = c("impulse")
    pos = np.column_stack([c("x"), c("y")])
    frac = np.einsum("ij,ij->i", pos - r[ci], tang[ci]) / ds[ci]
    ey = np.einsum("ij,ij->i", pos - (r[ci] + frac[:, None] * seg[ci]), nl[ci])
    sp = np.hypot(c("vx"), c("vy"))
    vdir = np.arctan2(c("vy"), c("vx")); beta = np.degrees((c("yaw") - vdir + np.pi) % (2 * np.pi) - np.pi)
    # each pass through ci 440..447 at speed
    k = 1; lap = 0
    while k < len(t):
        if 440 <= ci[k] <= 470 and th[k] == 0.0 and th[k - 1] == 1.0 and sp[k] > 50:
            lap += 1
            j = k
            while j < len(t) - 1 and ci[j] < 520 and imp[j] <= 100:
                j += 1
            w = slice(k, j + 1)
            res = "CRASH ci=%d" % ci[j] if imp[j] > 100 else "ok"
            print("%-16s %-4d %-9.2f %-7.2f %-6d %-5.1f %+-8.3f %+-8.3f %-9.1f %-8.1f %s" % (
                label, lap, ci[k] + frac[k], br[k], int(hb[w].sum()), sp[k], ey[w].max(), ey[w].min(), np.abs(beta[w]).max(), c("wz")[w].min(), res))
            k = j + 50
        else:
            k += 1
