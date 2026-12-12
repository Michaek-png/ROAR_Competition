"""sectors.py —— 按赛段列出用时。

用法：python sectors.py <base.npz> <名字=遥测文件.npz> [<名字=遥测文件.npz> ...]

    base.npz 就在本目录里（原版参考线的数据，用来定赛段边界）。遥测文件是 fast_run.py 生成的 *_telemetry.npz。
输出：每个遥测文件的每一圈一行（L1、L2、L3），列是 6 个赛段的用时（秒）。S1 到 S6 对应 1 到 6 号弯段，
    c448 等是该段刹车起点的参考线点号；S6 包含过线后到下一圈 1 号弯段之前的部分，所以最后一圈没有 S6。
    "max |beta|" 一行是第 2 圈各段的最大侧滑角（度）。某段出现 CRASH 表示那一段里发生了碰撞。
"""
import sys
import numpy as np

BOUNDS = [400, 640, 820, 1290, 1850, 2620]  # raceline indices just before each braking onset
NAMES = ["S1 c448", "S2 c681", "S3 c856", "S4 c1336", "S5 c1898", "S6 c2671+line"]


def load(path, r, tang, cum_s, L):
    d = np.load(path, allow_pickle=True)
    cols = list(d["cols"]); a = d["data"]
    c = lambda n: a[:, cols.index(n)]
    t = c("t"); ci = c("ci").astype(int)
    pos = np.column_stack([c("x"), c("y")])
    s = cum_s[ci] + np.einsum("ij,ij->i", pos - r[ci], tang[ci])
    # unwrap along laps
    ds = np.diff(s)
    wrap = np.concatenate([[0], np.cumsum(ds < -L / 2)])
    back = np.concatenate([[0], np.cumsum(ds > L / 2)])
    su = s + (wrap - back) * L
    imp = c("impulse")
    sp = np.hypot(c("vx"), c("vy"))
    vdir = np.arctan2(c("vy"), c("vx")); beta = np.degrees((c("yaw") - vdir + np.pi) % (2 * np.pi) - np.pi); beta[sp < 5] = 0
    frac = np.einsum("ij,ij->i", pos - r[ci], tang[ci]) / np.linalg.norm(np.roll(r, -1, axis=0) - r, axis=1)[ci]
    nl = np.column_stack([-tang[:, 1], tang[:, 0]])
    ey = np.einsum("ij,ij->i", pos - r[ci], nl[ci])
    # body-corner wall room: car half extents (2.396, 1.082) minus the half width already inside the stored clearances
    yaw_rel = (c("yaw") - np.arctan2(tang[ci][:, 1], tang[ci][:, 0]) + np.pi) % (2 * np.pi) - np.pi
    swing = 2.396 * np.abs(np.sin(yaw_rel)) + 1.082 * (np.cos(yaw_rel) - 1.0)
    room = np.minimum(LCLR[ci] - ey, RCLR[ci] + ey) - swing
    room[sp < 15] = 9.0
    return dict(t=t, su=su, imp=imp, ci=ci, elapsed=float(d["elapsed"]), lap_marks=d["lap_marks"], sp=sp, beta=beta, room=room)


def cross_time(t, su, target):
    k = np.where(su >= target)[0]
    if len(k) == 0 or k[0] == 0:
        return np.nan
    k = k[0]
    f = (target - su[k - 1]) / max(su[k] - su[k - 1], 1e-9)
    return t[k - 1] + f * (t[k] - t[k - 1])


def sector_table(T, L, cum_s):
    """returns list per flying pass: dict sector->time ; only for passes with no crash in between"""
    out = {}
    crash_t = T["t"][T["imp"] > 100.0]
    for lap in range(0, 4):
        for k in range(6):
            s0 = lap * L + cum_s[BOUNDS[k]]
            s1 = lap * L + cum_s[BOUNDS[k + 1]] if k < 5 else (lap + 1) * L + cum_s[BOUNDS[0]]
            t0 = cross_time(T["t"], T["su"], s0); t1 = cross_time(T["t"], T["su"], s1)
            if np.isnan(t0) or np.isnan(t1):
                continue
            if np.any((crash_t >= t0 - 1e-9) & (crash_t <= t1 + 1e-9)):
                out[(lap, k)] = np.nan
                continue
            out[(lap, k)] = t1 - t0
            m = (T["t"] >= t0) & (T["t"] <= t1)
            out[("beta", lap, k)] = float(np.abs(T["beta"][m]).max())
            out[("room", lap, k)] = float(T["room"][m].min())
    return out


if __name__ == "__main__":
    b = np.load(sys.argv[1])
    LCLR = b["l_clr"]; RCLR = b["r_clr"]
    r = b["r"]; M = len(r)
    seg = np.roll(r, -1, axis=0) - r; ds = np.linalg.norm(seg, axis=1); tang = seg / ds[:, None]
    cum_s = np.concatenate([[0.0], np.cumsum(ds[:-1])]); L = float(ds.sum())
    rows = []
    for spec in sys.argv[2:]:
        label, path = spec.split("=", 1)
        try:
            T = load(path, r, tang, cum_s, L)
        except Exception as e:  # noqa
            print(label, "load failed", e); continue
        tab = sector_table(T, L, cum_s)
        ncr = int(np.sum(np.diff((T["imp"] > 100.0).astype(int)) == 1) + (T["imp"][0] > 100))
        crash_ci = [int(T["ci"][k]) for k in np.where(T["imp"] > 100.0)[0]]
        rows.append((label, T, tab, crash_ci))
    print("%-14s %8s %-18s | " % ("run", "elapsed", "crash@ci") + " | ".join("%-13s" % n for n in NAMES))
    for label, T, tab, crash_ci in rows:
        for lap in range(0, 3):
            vals = [tab.get((lap, k), None) for k in range(6)]
            if all(v is None for v in vals):
                continue
            cells = " | ".join(("%-13s" % ("  --" if v is None else ("CRASH" if np.isnan(v) else "%.3f" % v))) for v in vals)
            print("%-14s %8.2f %-18s | %s" % (label + " L%d" % (lap + 1), T["elapsed"], str(crash_ci[:3]) if lap == 0 else "", cells))
            if lap == 1 or (lap == 0 and (1, 0) not in tab):
                cells = " | ".join(("%-13s" % ("" if ("beta", lap, k) not in tab else "%4.1f" % tab[("beta", lap, k)])) for k in range(6))
                print("%-14s %8s %-18s | %s" % ("   max |beta|", "", "", cells))
