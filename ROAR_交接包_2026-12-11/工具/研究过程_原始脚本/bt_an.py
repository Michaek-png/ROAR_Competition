import sys
import numpy as np
np.set_printoptions(linewidth=220, precision=2, suppress=True)
for name in sys.argv[1:]:
    d = np.load(name + "_telemetry.npz", allow_pickle=True)
    cols = list(d["cols"]); a = d["data"]; c = lambda n: a[:, cols.index(n)]
    t = c("t"); sp = np.hypot(c("vx"), c("vy")); ci = c("ci"); th = c("throttle"); br = c("brake"); hb = c("hand_brake"); yaw = c("yaw"); g = c("gear")
    k = 0
    while k < len(t):
        if 2425 <= ci[k] < 2490 and sp[k] > 60 and (th[k] == 0.0 or br[k] > 0 or g[k] < 1):
            seg = slice(k, k + 60)
            vv = sp[seg]; tt = t[seg]; dec = np.diff(vv) / np.diff(tt)
            vdir = np.arctan2(c("vy")[seg], c("vx")[seg]); beta = np.degrees((yaw[seg] - vdir + np.pi) % (2*np.pi) - np.pi)
            print("%s test at t=%.2f: th=%.1f br=%.1f hb=%.1f | gear seq: %s" % (name, t[k], th[k], br[k], hb[k], "".join("R" if x < 0 else str(int(x)) for x in g[k:k+50])))
            print("   v every 4 ticks:", vv[::4])
            print("   dv/dt every 4  :", dec[::4])
            print("   steady decel (ticks 10..40): %.2f  peak %.2f | max|beta| in test: %.1f deg | v0=%.1f v@44=%.1f dist=%.1f m | wz max %.1f" % (dec[10:40].mean(), dec[:44].min(), np.abs(beta[:44]).max(), vv[0], vv[44], np.sum(vv[:44]) * 0.05, np.abs(c("wz")[seg]).max()))
            k += 400
        else:
            k += 1
    print("   ", name, "elapsed", float(d["elapsed"]), "max impulse", c("impulse").max())
