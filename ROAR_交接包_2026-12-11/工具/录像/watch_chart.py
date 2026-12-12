"""Comparison picture: where the new version gains time over the original.  usage: watch_chart.py <hud.npz> <out.png>"""
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, Normalize  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from matplotlib.transforms import IdentityTransform  # noqa: E402

f_hud, out = sys.argv[1:3]
for f in ("msyh.ttc", "msyhbd.ttc"):
    fm.fontManager.addfont("C:/Windows/Fonts/" + f)
plt.rcParams["font.family"] = "Microsoft YaHei"
plt.rcParams["axes.unicode_minus"] = False
INK, INK2, GRID, BASE, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"

D = np.load(f_hud)
p_new, t_new, p_orig, t_orig, L = D["p_new"], D["t"], D["p_orig"], D["t_orig"], float(D["L"])
EN, EO = float(D["elapsed"]), float(D["elapsed_orig"])
pm_new, pm_orig = np.maximum.accumulate(p_new), np.maximum.accumulate(p_orig)
tn = lambda p: np.interp(p, pm_new, t_new)      # noqa: E731
to = lambda p: np.interp(p, pm_orig, t_orig)    # noqa: E731

# ---- gain per section, summed over the three laps ---------------------------------------------------------------------
ss = D["sector_s"]
bounds, names = [0.0], ["start"]
for lap in range(3):
    for j in range(6):
        bounds.append(lap * L + ss[j])
        names.append("C%d" % (j + 1))
Tn = np.array([0.0] + [float(tn(b)) for b in bounds[1:]] + [EN])
To = np.array([0.0] + [float(to(b)) for b in bounds[1:]] + [EO])
gain = np.diff(To) - np.diff(Tn)
keys = ["start", "C1", "C2", "C3", "C4", "C5", "C6"]
vals = [float(sum(g for g, n in zip(gain, names) if n == key)) for key in keys]
labels = ["起步段", "1 号弯段", "2 号弯段", "3 号弯段", "4 号弯段", "5 号弯段", "6 号弯段"]
print("section gains", np.round(vals, 3), "sum %.3f" % sum(vals))

# ---- local gain along a flying lap (laps 2 and 3 averaged), seconds per 100 m -------------------------------------------
ds = 20.0
s = np.arange(0, L, ds)
g, cnt = np.zeros(len(s)), np.zeros(len(s))
pend = min(p_new[-1], p_orig[-1])
for lap in (1, 2):
    p0 = lap * L + s
    ok = p0 + ds <= pend
    gg = (to(p0 + ds) - to(p0)) - (tn(p0 + ds) - tn(p0))
    g[ok] += gg[ok]
    cnt[ok] += 1
g = g / np.maximum(cnt, 1) * (100.0 / ds)
kk = 5
gs = np.convolve(np.concatenate([g[-kk:], g, g[:kk]]), np.ones(kk) / kk, mode="same")[kk:-kk]
print("local gain s/100m: min %.3f max %.3f" % (gs.min(), gs.max()))

WP, S, s0 = D["wp"], D["S"], float(D["s0"])
swp = (S[:-1] - s0) % L
gw = np.interp(swp, s + ds / 2, gs, period=L)
area = 0.5 * np.sum(WP[:, 0] * np.roll(WP[:, 1], -1) - np.roll(WP[:, 0], -1) * WP[:, 1])


def disp(p):
    p = np.asarray(p, dtype=float)
    q = np.stack([p[..., 0], -p[..., 1] if area < 0 else p[..., 1]], -1)
    if np.ptp(WP[:, 1]) > np.ptp(WP[:, 0]):
        q = np.stack([-q[..., 1], q[..., 0]], -1)
    return q


fig = plt.figure(figsize=(9, 12.8), dpi=120, facecolor="white")
fig.text(0.06, 0.972, "新版比原版快在哪里", fontsize=24, fontweight="bold", color=INK, va="top")
fig.text(0.06, 0.937, "ROAR 蒙扎赛道 · 三圈总用时 · 官方评测流程", fontsize=12.5, color=INK2, va="top")

# stat tiles
for x, lab, val, size in ((0.06, "原版", "%.2f 秒" % EO, 23), (0.36, "新版", "%.2f 秒" % EN, 23)):
    fig.text(x, 0.898, lab, fontsize=12.5, color=INK2, va="top")
    fig.text(x, 0.874, val, fontsize=size, fontweight="bold", color=INK, va="top")
fig.text(0.66, 0.898, "快了", fontsize=12.5, color=INK2, va="top")
fig.text(0.66, 0.880, "%.2f 秒" % (EO - EN), fontsize=38, fontweight="bold", color=INK, va="top")

# lap table
ln, lo = D["laps_new"], D["laps_orig"]
cols_x = [0.06, 0.30, 0.46, 0.62]
y0 = 0.818
for x, h in zip(cols_x[1:], ("第 1 圈", "第 2 圈", "第 3 圈")):
    fig.text(x, y0, h, fontsize=11.5, color=INK2, va="top", ha="right")
for r, (lab, arr, wt) in enumerate((("原版圈速", lo, "normal"), ("新版圈速", ln, "bold"), ("每圈快了", lo - ln, "normal"))):
    y = y0 - 0.0215 * (r + 1)
    fig.text(cols_x[0], y, lab, fontsize=11.5, color=INK2, va="top")
    for x, v in zip(cols_x[1:], arr):
        fig.text(x, y, "%.2f" % v, fontsize=12.5, color=INK, va="top", ha="right", fontweight=wt)
fig.add_artist(plt.Line2D([0.06, 0.94], [0.732, 0.732], color=GRID, lw=1))

# ---- map --------------------------------------------------------------------------------------------------------------
fig.text(0.06, 0.716, "赛道上哪里更快", fontsize=16, fontweight="bold", color=INK, va="top")
fig.text(0.06, 0.690, "颜色越蓝，新版在这一段省的时间越多（第 2、3 圈平均）", fontsize=11.5, color=INK2, va="top")
ax = fig.add_axes([0.05, 0.405, 0.90, 0.272])
q = disp(np.vstack([WP, WP[:1]]))
segs = np.stack([q[:-1], q[1:]], 1)
vm = 0.09
cmap = LinearSegmentedColormap.from_list("div", ["#b3261f", "#ec4647", "#efefef", "#257de0", "#0f4a96"])
ax.add_collection(LineCollection(segs, colors="#b9b9b9", linewidths=7.6, capstyle="round", zorder=1))
lc = LineCollection(segs, cmap=cmap, norm=Normalize(-vm, vm), linewidths=5.0, capstyle="round", zorder=2)
lc.set_array(gw)
ax.add_collection(lc)
ctr = q.mean(0)
# label offsets in points (x right, y up), chosen by hand so that no label sits on the track
LAB = [((15, 5), "left", "center"), ((13, -3), "left", "center"), ((0, -15), "center", "top"), ((-9, -13), "right", "top"),
       ((2, -14), "center", "top"), ((-12, -15), "right", "top")]
for j, c in enumerate(D["corners"]):
    m = disp(c)
    off, ha, va = LAB[j]
    ax.annotate("%d 号弯" % (j + 1), xy=(m[0], m[1]), xytext=off, textcoords="offset points", fontsize=11.5, color=INK,
                ha=ha, va=va, zorder=3)
a, b = disp(WP[0]), disp(WP[40])
v = (a - ctr) / max(1e-9, np.hypot(*(a - ctr)))
tdir = (b - a) / np.hypot(*(b - a))
nrm = np.array([-tdir[1], tdir[0]])
ax.plot([a[0] - nrm[0] * 28, a[0] + nrm[0] * 28], [a[1] - nrm[1] * 28, a[1] + nrm[1] * 28], color=INK, lw=2.2, zorder=4,
        solid_capstyle="butt")
side = nrm if np.dot(nrm, v) > 0 else -nrm
p0 = a + side * 75 + tdir * 20
ax.annotate("", xy=p0 + tdir * 210, xytext=p0, arrowprops=dict(arrowstyle="-|>", color=INK2, lw=1.4), zorder=4)
ax.annotate("起点 / 终点", xy=(p0[0], p0[1]), xytext=(16, 17), textcoords="offset points", fontsize=11, color=INK2, ha="left",
            va="bottom")
ax.set_aspect("equal")
pad = 150
ax.set_xlim(q[:, 0].min() - pad, q[:, 0].max() + pad)
ax.set_ylim(q[:, 1].max() + pad, q[:, 1].min() - pad)
ax.axis("off")
# colour scale
cax = fig.add_axes([0.09, 0.432, 0.30, 0.011])
cb = fig.colorbar(lc, cax=cax, orientation="horizontal", ticks=[-vm, 0, vm])
cb.outline.set_visible(False)
cb.ax.tick_params(length=0, labelsize=10, colors=INK2)
cb.ax.set_xticklabels(["慢 0.09", "0", "快 0.09"])
fig.text(0.09, 0.452, "每 100 米快或慢多少秒", fontsize=10.5, color=INK2, va="bottom")
fig.add_artist(plt.Line2D([0.06, 0.94], [0.392, 0.392], color=GRID, lw=1))

# ---- bars -------------------------------------------------------------------------------------------------------------
fig.text(0.06, 0.376, "各段省了多少秒（三圈合计 %.2f 秒）" % (EO - EN), fontsize=16, fontweight="bold", color=INK, va="top")
fig.text(0.06, 0.350, "每段从该弯的刹车点算到下一个弯的刹车点；6 号弯段包含冲线后的发车直道", fontsize=11.5, color=INK2, va="top")
bx = fig.add_axes([0.20, 0.075, 0.70, 0.255])
n = len(vals)
bx.set_xlim(0, 0.8)
bx.set_ylim(n - 0.5, -0.5)
bx.set_yticks(range(n))
bx.set_yticklabels(labels, fontsize=12.5, color=INK)
bx.set_xticks([0, 0.2, 0.4, 0.6, 0.8])
bx.set_xticklabels(["0", "0.2", "0.4", "0.6", "0.8"], fontsize=11, color=INK2)
bx.tick_params(axis="both", length=0, pad=8)
bx.xaxis.grid(True, color=GRID, lw=1)
bx.set_axisbelow(True)
for sp in bx.spines.values():
    sp.set_visible(False)
bx.axvline(0, color=BASE, lw=1.2, zorder=3)
fig.canvas.draw()
half = 15.0   # bar half-thickness, px
for i, v in enumerate(vals):
    x0, yc = bx.transData.transform((0, i))
    x1, _ = bx.transData.transform((v, i))
    fig.add_artist(FancyBboxPatch((x0, yc - half), x1 - x0, 2 * half, boxstyle="round,pad=0,rounding_size=8", fc=BLUE, ec="none",
                                  transform=IdentityTransform(), zorder=2))
    fig.add_artist(Rectangle((x0, yc - half), min(12, x1 - x0), 2 * half, fc=BLUE, ec="none", transform=IdentityTransform(),
                             zorder=2))
    bx.text(v + 0.012, i, "%.2f" % v, fontsize=12.5, color=INK, va="center", ha="left")
fig.text(0.06, 0.040, "数据：新版取自今天上午录制的官方流程运行（%.2f 秒，零碰撞）；原版取自成绩相同的一次\n"
         "不带相机运行（%.2f 秒）。各段数值来自这一对运行；换一次运行，单段会有百分之几秒的波动。" % (EN, EO),
         fontsize=10, color=INK2, va="top", linespacing=1.5)
fig.savefig(out, dpi=120, facecolor="white")
print("saved", out)
