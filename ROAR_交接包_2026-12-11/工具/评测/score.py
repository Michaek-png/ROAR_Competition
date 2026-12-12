"""score.py —— 一次运行的摘要：成绩、圈速、碰撞冲量、全圈最小离墙余量、横向偏差、侧滑角、刹车时间占比。

用法：python score.py <submission.py> <遥测文件.npz>

    min room 是整圈（车速 20 m/s 以上）参考点离墙余量的最小值，通常出现在发车直道的几处轻微弯折，不在六个刹车弯。
"""
import base64, re, sys, zlib
import numpy as np

src = open(sys.argv[1], encoding="utf-8").read()
m = re.search(r"_MONZA_RACELINE_B64 = \((.*?)\n\)", src, re.S)
raw = zlib.decompress(base64.b64decode("".join(re.findall(r'"([^"]*)"', m.group(1)))))
M = int(np.frombuffer(raw[:4], dtype="<u4")[0]); p0 = np.frombuffer(raw[4:20], dtype="<f8"); off = 20
dq = np.frombuffer(raw[off:off + (M - 1) * 4], dtype="<i2").reshape(-1, 2).astype(float); off += (M - 1) * 4
l = np.frombuffer(raw[off:off + M * 2], dtype="<u2") / 100.0; off += M * 2
rc = np.frombuffer(raw[off:off + M * 2], dtype="<u2") / 100.0
r = np.vstack([p0, p0 + np.cumsum(dq, axis=0) / 2000.0])
tel = np.load(sys.argv[2], allow_pickle=True)
D = tel["data"]; cols = list(tel["cols"]); c = {n: D[:, i] for i, n in enumerate(cols)}
ci = c["ci"].astype(int) % M
seg = np.roll(r, -1, axis=0) - r; ds = np.linalg.norm(seg, axis=1); tang = seg / ds[:, None]
ln = np.column_stack([-tang[:, 1], tang[:, 0]])
pos = np.column_stack([c["x"], c["y"]])
ey = np.einsum("ij,ij->i", pos - r[ci], ln[ci])
v = np.hypot(c["vx"], c["vy"])
ok = v > 20
room_l = (l[ci] - ey)[ok]; room_r = (rc[ci] + ey)[ok]
room = np.minimum(room_l, room_r)
lm = list(tel["lap_marks"]); el = float(tel["elapsed"])
laps = [lm[0], lm[1] - lm[0], el - lm[1]] if len(lm) >= 2 else lm
imp = c["impulse"]
vel_yaw = np.arctan2(c["vy"], c["vx"]); beta = (vel_yaw - c["yaw"] + np.pi) % (2 * np.pi) - np.pi
dvy = (np.roll(vel_yaw, -1) - np.roll(vel_yaw, 1) + np.pi) % (2 * np.pi) - np.pi
ayc = np.abs(v * dvy / 0.1)[60:-3]
print(f"ELAPSED {el:.2f}  laps {' / '.join(f'{x:.2f}' for x in laps)}  max impulse {imp.max():.1f} (ticks>0: {int((imp>0).sum())})  "
      f"min room {room.min():.3f}  ticks room<0.10: {int((room<0.10).sum())} <0.05: {int((room<0.05).sum())}  |e_y| max {np.abs(ey[ok]).max():.2f} rms {np.sqrt(np.mean(ey[ok]**2)):.3f}  "
      f"ay max {ayc.max():.1f} p99 {np.percentile(ayc,99):.1f}  |beta| max {np.degrees(np.abs(beta[ok]).max()):.1f}deg  brake% {100*np.mean(c['brake']>0):.1f}")
