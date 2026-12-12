"""margin.py —— 多次运行里，每个刹车弯每次通过的最小离墙余量。

用法：python margin.py <submission.py> <遥测文件或通配符> [...]      例如  margin.py submission.py "out\\*_telemetry.npz"

    离墙余量 = 参考线在该点存的离墙距离 - 车偏离参考线的量（米）。只统计六个刹车弯附近（C1 到 C6）。
输出第一行：运行次数、其中撞了几次、起步头 8 拍的挡位序列（R 是倒挡）、加速到 10 m/s 的用时范围。
    之后每个弯一行：通过次数、余量的最小值 / 10% 分位 / 中位数，以及最小值出现在哪个点号、哪一侧、哪个文件。
"""
import base64, glob, re, sys, zlib
import numpy as np

src = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"_MONZA_RACELINE_B64 = \((.*?)\n\)", src, re.S)
raw = zlib.decompress(base64.b64decode("".join(re.findall(r'"([^"]*)"', m.group(1)))))
M = int(np.frombuffer(raw[:4], dtype="<u4")[0]); p0 = np.frombuffer(raw[4:20], dtype="<f8"); off = 20
dq = np.frombuffer(raw[off:off + (M - 1) * 4], dtype="<i2").reshape(-1, 2).astype(float); off += (M - 1) * 4
l = np.frombuffer(raw[off:off + M * 2], dtype="<u2") / 100.0; off += M * 2
rc = np.frombuffer(raw[off:off + M * 2], dtype="<u2") / 100.0
r = np.vstack([p0, p0 + np.cumsum(dq, axis=0) / 2000.0])
seg = np.roll(r, -1, axis=0) - r; ds = np.linalg.norm(seg, axis=1); tang = seg / ds[:, None]
ln = np.column_stack([-tang[:, 1], tang[:, 0]])
WIN = [("C1", 440, 560), ("C2", 670, 780), ("C3", 850, 1000), ("C4", 1330, 1480), ("C5", 1890, 2100), ("C6", 2665, 2790)]

files = []
for a in sys.argv[2:]:
    files += sorted(glob.glob(a))
if not files:
    print("没有找到遥测文件：", sys.argv[2:])
    sys.exit(2)
allm = {w[0]: [] for w in WIN}; gears = {}; tv10 = []; crashed = 0
for p in files:
    tel = np.load(p, allow_pickle=True); D = tel["data"]; cols = list(tel["cols"]); c = {n: D[:, i] for i, n in enumerate(cols)}
    ci = c["ci"].astype(int) % M
    pos = np.column_stack([c["x"], c["y"]])
    ey = np.einsum("ij,ij->i", pos - r[ci], ln[ci])
    v = np.hypot(c["vx"], c["vy"])
    room = np.minimum(l[ci] - ey, rc[ci] + ey)
    side = np.where(l[ci] - ey < rc[ci] + ey, 1, -1)
    g = c["gear"][:8].astype(int); s = "".join("R" if x < 0 else str(x) for x in g); gears[s] = gears.get(s, 0) + 1
    tv10.append(float(c["t"][np.argmax(v > 10)] - c["t"][0]))
    if c["impulse"].max() > 100: crashed += 1
    # split into passes: contiguous stretches inside each window
    for name, i0, i1 in WIN:
        inside = (ci >= i0) & (ci < i1) & (v > 15)
        idx = np.flatnonzero(inside)
        if len(idx) == 0: continue
        brk = np.flatnonzero(np.diff(idx) > 5)
        starts = np.r_[idx[0], idx[brk + 1]]; ends = np.r_[idx[brk], idx[-1]]
        for s0, s1 in zip(starts, ends):
            k = s0 + int(np.argmin(room[s0:s1 + 1]))
            allm[name].append((float(room[k]), int(ci[k]), int(side[k]), float(ey[k]), p))
print(f"{len(files)} runs, crashed {crashed}; gear8 {gears}; t(v>10) min {min(tv10):.2f} max {max(tv10):.2f}")
for name, _, _ in WIN:
    a = allm[name]
    if not a: continue
    rm = np.array([x[0] for x in a]); w = a[int(np.argmin(rm))]
    print(f"  {name}: passes {len(a):3d}  margin min {rm.min():+.3f} p10 {np.percentile(rm,10):+.3f} median {np.median(rm):+.3f}  worst at ci {w[1]} side {'L' if w[2]>0 else 'R'} ey {w[3]:+.2f}  ({w[4].replace(chr(92), '/').split('/')[-1][:40]})")
