"""Watch video: camera frames of the new run + HUD (time, lap, speed, pedals, mini-map with the original version as a
ghost, live gap).  Output is a still PNG when <out> ends with .png (frame at t0), otherwise an H.264 MP4.
usage: compose.py <raw.mp4> <hud.npz> <out> <ffmpeg> <width> <crf> [t0 t1]"""
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

raw, f_hud, out, ffmpeg = sys.argv[1:5]
W = int(sys.argv[5])
CRF = sys.argv[6]
T0 = float(sys.argv[7]) if len(sys.argv) > 7 else 0.0
T1 = float(sys.argv[8]) if len(sys.argv) > 8 else 1e9
H = W * 3 // 4
k = W / 800.0          # layout is written in an 800x600 base frame
SS = 3                 # supersampling of the static layer

D = np.load(f_hud)
T, KMH, THR, BRK, HB, XY, GXY = D["t"], D["kmh"], D["thr"], D["brk"], D["hb"], D["xy"], D["gxy"]
GAP_T, GAP_M, LAP, WP, CORNERS = D["gap_t"], D["gap_m"], D["lap"], D["wp"], D["corners"]
MARKS, LAPS_NEW, LAPS_ORIG = D["marks"], D["laps_new"], D["laps_orig"]
EL_NEW, EL_ORIG, MAX_IMP = float(D["elapsed"]), float(D["elapsed_orig"]), float(D["max_imp"])
NF = len(T)
_ok = (KMH >= 60.0) & (D["kmh_orig"][:NF] >= 60.0)
I_GAP = int(np.argmax(_ok)) + 20

F_CJK, F_NUM = "C:/Windows/Fonts/msyhbd.ttc", "C:/Windows/Fonts/bahnschrift.ttf"
WHITE, DIM, ORANGE = (245, 246, 248), (188, 194, 203), (255, 172, 28)
GREEN, RED, YELLOW, PANEL = (64, 214, 116), (242, 74, 74), (250, 212, 60), (8, 12, 18, 168)


def cjk(px, s=1.0):
    return ImageFont.truetype(F_CJK, max(8, int(round(px * k * s))))


def num(px, s=1.0):
    f = ImageFont.truetype(F_NUM, max(8, int(round(px * k * s))))
    try:
        f.set_variation_by_axes([600, 100])
    except Exception:
        pass
    return f


def X(v):
    return int(round(v * k))


# ---- mini-map transform: shown clockwise (as driven), rotated to landscape -------------------------------------------
area = 0.5 * np.sum(WP[:, 0] * np.roll(WP[:, 1], -1) - np.roll(WP[:, 0], -1) * WP[:, 1])


def _disp(p):
    p = np.asarray(p, dtype=float)
    q = np.stack([p[..., 0], -p[..., 1] if area < 0 else p[..., 1]], -1)
    if np.ptp(WP[:, 1]) > np.ptp(WP[:, 0]):
        q = np.stack([-q[..., 1], q[..., 0]], -1)
    return q


MAPBOX = (502.0, 24.0, 770.0, 160.0)
_q = _disp(WP)
_mn, _mx = _q.min(0), _q.max(0)
_s = min((MAPBOX[2] - MAPBOX[0]) / (_mx[0] - _mn[0]), (MAPBOX[3] - MAPBOX[1]) / (_mx[1] - _mn[1]))
_off = np.array([(MAPBOX[0] + MAPBOX[2]) / 2, (MAPBOX[1] + MAPBOX[3]) / 2]) - _s * (_mn + _mx) / 2


def to_map(p):
    return _disp(p) * _s + _off      # base-frame pixels


P1 = (14, 14, 252, 112)
P2 = (14, 498, 252, 586)
P3 = (488, 14, 786, 212)


def sprite(kind):
    r = 5.2 * k
    n = int(np.ceil(r * 2 + 6))
    big = Image.new("RGBA", (n * 4, n * 4), (0, 0, 0, 0))
    d = ImageDraw.Draw(big)
    c = n * 2
    R = r * 4
    if kind == "new":
        d.ellipse([c - R - 5, c - R - 5, c + R + 5, c + R + 5], fill=(10, 12, 16, 255))
        d.ellipse([c - R, c - R, c + R, c + R], fill=ORANGE + (255,))
    else:
        d.ellipse([c - R - 4, c - R - 4, c + R + 4, c + R + 4], fill=(10, 12, 16, 230))
        d.ellipse([c - R, c - R, c + R, c + R], fill=(255, 255, 255, 255))
        d.ellipse([c - R * 0.52, c - R * 0.52, c + R * 0.52, c + R * 0.52], fill=(10, 12, 16, 255))
    return big.convert("RGBa").resize((n, n), Image.LANCZOS).convert("RGBA"), n // 2


SP_NEW, SP_OLD = sprite("new"), sprite("old")


def build_static():
    ov = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)
    z = k * SS

    def Z(v):
        return int(round(v * z))

    for p in (P1, P2, P3):
        d.rounded_rectangle([Z(p[0]), Z(p[1]), Z(p[2]), Z(p[3])], radius=Z(10), fill=PANEL)
    pts = [tuple(v) for v in (to_map(np.vstack([WP, WP[:1]])) * z)]
    d.line(pts, fill=(232, 234, 238, 255), width=Z(2.6), joint="curve")
    # start / finish mark
    a, b = to_map(WP[0]), to_map(WP[3])
    tdir = (b - a) / max(1e-9, np.hypot(*(b - a)))
    nrm = np.array([-tdir[1], tdir[0]])
    d.line([tuple((a - nrm * 6) * z), tuple((a + nrm * 6) * z)], fill=(255, 255, 255, 255), width=Z(2.2))
    ctr = to_map(WP).mean(0)
    f_c = cjk(11.5, SS)
    for j, c in enumerate(CORNERS):
        m = to_map(c)
        v = m - ctr
        v = v / max(1e-9, np.hypot(*v))
        q = m + v * 12
        d.text((q[0] * z, q[1] * z), str(j + 1), font=num(13.5, SS), fill=(222, 226, 233, 255), anchor="mm")
    # legend
    y = 194
    for sp, lab, x in ((SP_NEW, "新版", 502), (SP_OLD, "原版", 566)):
        big = sp[0].resize((sp[0].width * SS, sp[0].height * SS), Image.LANCZOS)
        ov.alpha_composite(big, (Z(x) - big.width // 2 + Z(6), Z(y) - big.height // 2))
        d.text((Z(x + 16), Z(y)), lab, font=f_c, fill=WHITE + (255,), anchor="lm")
    # speed unit and pedal labels
    d.text((Z(160), Z(566)), "km/h", font=num(15, SS), fill=DIM + (255,), anchor="ls")
    for x, lab in ((205, "油"), (231, "刹")):
        d.rounded_rectangle([Z(x - 9), Z(508), Z(x + 9), Z(562)], radius=Z(3), fill=(255, 255, 255, 40))
        d.text((Z(x), Z(574)), lab, font=cjk(10.5, SS), fill=DIM + (255,), anchor="mm")
    return ov.convert("RGBa").resize((W, H), Image.LANCZOS).convert("RGBA")


OV = build_static()
OV_RGB, OV_A = OV.convert("RGB"), OV.getchannel("A")
f_lab, f_time, f_small, f_speed, f_gap, f_gaplab, f_badge = cjk(15), num(35), num(13.5), num(50), num(22), cjk(12.5), cjk(11)
f_small_c = cjk(11.5)


def fmt_time(t):
    m = int(t // 60)
    return "%d:%05.2f" % (m, t - 60 * m)


def draw_hud(frame, i):
    frame.paste(OV_RGB, (0, 0), OV_A)
    d = ImageDraw.Draw(frame)
    t = T[i]
    d.text((X(28), X(40)), "新版", font=f_lab, fill=ORANGE, anchor="ls")
    d.text((X(238), X(40)), "第 %d / 3 圈" % min(3, int(LAP[i])), font=f_lab, fill=WHITE, anchor="rs")
    d.text((X(27), X(80)), fmt_time(t), font=f_time, fill=WHITE, anchor="ls")
    done = [lt for j, lt in enumerate(LAPS_NEW[:2]) if t >= MARKS[j]]
    if done:
        x = X(28)
        for j, lt in enumerate(done):
            d.text((x, X(102)), "圈%d" % (j + 1), font=f_small_c, fill=DIM, anchor="ls")
            x += X(27)
            d.text((x, X(102)), "%.2f" % lt, font=f_small, fill=WHITE, anchor="ls")
            x += X(62)
    else:
        d.text((X(28), X(102)), "官方评测流程实录", font=f_small_c, fill=DIM, anchor="ls")
    # speed + pedals
    j = i - i % 2
    d.text((X(154), X(566)), "%d" % round(KMH[j]), font=f_speed, fill=WHITE, anchor="rs")
    for x, val, col in ((205, THR[i], GREEN), (231, BRK[i], RED)):
        if val > 0.02:
            h = 54 * min(1.0, float(val))
            d.rounded_rectangle([X(x - 9), X(562 - h), X(x + 9), X(562)], radius=X(3), fill=col)
    if HB[i] > 0.5:
        d.rounded_rectangle([X(26), X(506), X(70), X(526)], radius=X(4), fill=YELLOW)
        d.text((X(48), X(516)), "手刹", font=f_badge, fill=(20, 20, 20), anchor="mm")
    # mini-map dots
    g = to_map(GXY[i]) * k
    m = to_map(XY[i]) * k
    frame.paste(SP_OLD[0], (int(round(g[0])) - SP_OLD[1], int(round(g[1])) - SP_OLD[1]), SP_OLD[0])
    frame.paste(SP_NEW[0], (int(round(m[0])) - SP_NEW[1], int(round(m[1])) - SP_NEW[1]), SP_NEW[0])
    # gap
    j = i - i % 4
    gt, gm = float(GAP_T[j]), float(GAP_M[j])
    txt = "%.2f s" % abs(gt) if i >= I_GAP else "起步"
    d.text((X(774), X(201)), txt, font=f_gap if i >= I_GAP else f_lab, fill=ORANGE, anchor="rs")
    wn = d.textlength(txt, font=f_gap if i >= I_GAP else f_lab)
    d.text((X(774) - wn - X(8), X(200)), ("领先" if gt >= 0 else "落后") + " %d 米" % round(abs(gm)), font=f_gaplab, fill=WHITE, anchor="rs")


def end_card(frame):
    dark = Image.blend(frame, Image.new("RGB", frame.size, (6, 9, 14)), 0.62)
    d = ImageDraw.Draw(dark)
    cx = W // 2
    d.text((cx, X(276)), "三圈  %.2f s" % EL_NEW, font=cjk(46), fill=WHITE, anchor="ms")
    d.text((cx, X(322)), "原版 %.2f s  ·  快 %.2f s" % (EL_ORIG, EL_ORIG - EL_NEW), font=cjk(22), fill=ORANGE, anchor="ms")
    d.text((cx, X(374)), "新版圈速  %.2f / %.2f / %.2f" % tuple(LAPS_NEW), font=cjk(17), fill=WHITE, anchor="ms")
    d.text((cx, X(402)), "原版圈速  %.2f / %.2f / %.2f" % tuple(LAPS_ORIG), font=cjk(17), fill=DIM, anchor="ms")
    msg = "本次录制全程零碰撞（碰撞传感器冲量始终为 0）" if MAX_IMP == 0 else "本次录制最大碰撞冲量 %.0f" % MAX_IMP
    d.text((cx, X(450)), msg, font=cjk(15), fill=WHITE, anchor="ms")
    d.text((cx, X(478)), "官方评测流程实录 · 官方相机视角 · 20 帧/秒实时", font=cjk(13), fill=DIM, anchor="ms")
    return dark


i0 = max(0, int(round(T0 * 20)))
i1 = min(NF - 1, int(round(T1 * 20)))
still = out.lower().endswith(".png")
nbytes = W * H * 3
dec = subprocess.Popen([ffmpeg, "-loglevel", "error", "-i", raw, "-vf", "scale=%d:%d:flags=lanczos" % (W, H), "-f", "rawvideo",
                        "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, bufsize=nbytes * 2)
enc = None
if not still:
    enc = subprocess.Popen([ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (W, H),
                            "-r", "20", "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", CRF, "-pix_fmt", "yuv420p",
                            "-movflags", "+faststart", out], stdin=subprocess.PIPE)
i, last, written = 0, None, 0
while True:
    buf = dec.stdout.read(nbytes)
    if len(buf) < nbytes:
        break
    if i < i0:
        i += 1
        continue
    if i > i1:
        break
    frame = Image.frombytes("RGB", (W, H), buf)
    draw_hud(frame, i)
    if still:
        frame.save(out)
        break
    enc.stdin.write(frame.tobytes())
    written += 1
    last = frame
    i += 1
dec.kill()
if enc is not None:
    if last is not None and i1 >= NF - 1:
        card = end_card(last).tobytes()
        for _ in range(110):
            enc.stdin.write(card)
        written += 110
    enc.stdin.close()
    enc.wait()
print("gap shown from frame", I_GAP, "t=%.2f gap there %.2f" % (T[I_GAP], GAP_T[I_GAP]))
print("done", out, "frames", written, "last index", i)
