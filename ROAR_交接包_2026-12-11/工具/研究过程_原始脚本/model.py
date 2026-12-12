"""Offline port of the submission's track model / velocity profile (no CARLA needed).

Reads submission.py as TEXT (never imports it), decodes the embedded raceline and
re-implements _build_track_model faithfully, parameterised so sensitivities can be probed.
"""
import base64
import math
import re
import zlib

import numpy as np

DEFAULTS = dict(
    ay_max=30.0,
    jy_max=999.0,
    a_brake_hb=26.0,
    hb_lead_pts=27,
    a_brake_straight=16.5,
    a_brake_turn=8.0,
    v_max=71.56,
    hb_k_lim=0.0025,
    hb_v_err=0.35,
    hb_v_min=36.0,
    acc_a0=4.55,
    acc_c=0.0405,
    acc_scale=1.0,
    acc_lat_coupling=0.85,
)


def load_raceline(path):
    src = open(path, encoding="utf-8").read()
    m = re.search(r"_MONZA_RACELINE_B64 = \((.*?)\n\)", src, re.S)
    b64 = "".join(re.findall(r'"([^"]*)"', m.group(1)))
    raw = zlib.decompress(base64.b64decode(b64))
    M = int(np.frombuffer(raw[:4], dtype="<u4")[0])
    p0 = np.frombuffer(raw[4:20], dtype="<f8")
    off = 20
    dq_bytes = (M - 1) * 2 * 2
    dq = np.frombuffer(raw[off:off + dq_bytes], dtype="<i2").reshape(-1, 2).astype(np.float64)
    off += dq_bytes
    l_clr = np.frombuffer(raw[off:off + M * 2], dtype="<u2").astype(np.float64) / 100.0
    off += M * 2
    r_clr = np.frombuffer(raw[off:off + M * 2], dtype="<u2").astype(np.float64) / 100.0
    off += M * 2
    r = np.vstack([p0, p0 + np.cumsum(dq, axis=0) / 2000.0])
    return r, l_clr, r_clr, len(raw) - off


def geometry(r):
    r_prev = np.roll(r, 1, axis=0)
    r_next = np.roll(r, -1, axis=0)
    seg = r_next - r
    ds = np.maximum(np.linalg.norm(seg, axis=1), 1e-6)
    tang = seg / ds[:, None]
    left_n = np.column_stack([-tang[:, 1], tang[:, 0]])
    v1 = r - r_prev
    v2 = r_next - r
    v3 = r_next - r_prev
    d1 = np.linalg.norm(v1, axis=1)
    d2 = np.linalg.norm(v2, axis=1)
    d3 = np.linalg.norm(v3, axis=1)
    cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
    kappa = 2.0 * cross / np.maximum(d1 * d2 * d3, 1e-12)
    cum_s = np.concatenate([[0.0], np.cumsum(ds[:-1])])
    return dict(ds=ds, tang=tang, left_n=left_n, kappa=kappa, cum_s=cum_s, total_len=float(ds.sum()))


def accel(v, p):
    if v >= p["v_max"]:
        return 0.0
    return max(0.0, (p["acc_a0"] - p["acc_c"] * v) * p["acc_scale"] * min(1.0, (p["v_max"] - v) / 1.5))


def profile(kappa, ds, p=None, ay_arr=None, v_init=None, return_parts=False):
    """Faithful port of the submission's 3-zone profile. Returns v (and limiter tags)."""
    q = dict(DEFAULTS)
    if p:
        q.update(p)
    p = q
    M = len(kappa)
    if ay_arr is None:
        ay_arr = np.full(M, p["ay_max"], dtype=np.float64)
    k_abs = np.abs(kappa)
    lead = max(1, int(p["hb_lead_pts"]))
    k_ahead = np.zeros(M)
    for off in range(lead + 1):
        k_ahead = np.maximum(k_ahead, np.roll(k_abs, -off))
    v_lat = np.minimum(p["v_max"], np.sqrt(ay_arr / np.maximum(k_abs, 1e-7)))
    v = v_lat.copy()
    tag = np.zeros(M, dtype=np.int8)  # 0 = lat/vmax limited, 1 = brake limited, 2 = accel limited
    hb_zone = np.zeros(M, dtype=bool)
    for _ in range(2):
        for i in range(M - 1, -1, -1):
            j = (i + 1) % M
            v_next = v[j]
            ay_i = ay_arr[i]
            ratio = min(0.995, (v_next * v_next) * k_abs[i] / ay_i)
            hb = False
            if ratio < 0.08 and k_ahead[i] < p["hb_k_lim"] and p["hb_v_err"] < 100.0 and v_next > p["hb_v_min"]:
                cap = p["a_brake_hb"]
                hb = True
            elif ratio < 0.15:
                cap = p["a_brake_straight"]
            elif ratio < 0.35:
                cap = p["a_brake_turn"] + (p["a_brake_straight"] - p["a_brake_turn"]) * ((0.35 - ratio) / 0.20)
            else:
                cap = p["a_brake_turn"]
            ax = cap * math.sqrt(max(0.0, 1.0 - ratio * ratio))
            v_allow = math.sqrt(v_next * v_next + 2.0 * ax * ds[i])
            if v_allow < v[i]:
                v[i] = v_allow
                tag[i] = 1
                hb_zone[i] = hb
    if v_init is not None:
        i0, v0 = v_init
        v = v.copy()
    for _ in range(2):
        for i in range(M):
            j = (i + 1) % M
            vi = v[i]
            ratio = min(0.995, (vi * vi) * k_abs[i] / ay_arr[i])
            ax = accel(vi, p) * math.sqrt(max(0.0, 1.0 - p["acc_lat_coupling"] * ratio * ratio))
            v_next_max = math.sqrt(vi * vi + 2.0 * ax * ds[i])
            if v_next_max < v[j]:
                v[j] = v_next_max
                tag[j] = 2
                hb_zone[j] = False
    if return_parts:
        return v, tag, hb_zone, v_lat
    return v


def lap_time(v, ds):
    v_next = np.roll(v, -1)
    return float(np.sum(2.0 * ds / (v + v_next)))


def seg_times(v, ds):
    v_next = np.roll(v, -1)
    return 2.0 * ds / (v + v_next)


def standing_start_time(kappa, ds, v_fly, i_start, p=None, laps=3, ay_arr=None):
    """Time for `laps` laps starting at rest from index i_start, limited by the flying profile."""
    q = dict(DEFAULTS)
    if p:
        q.update(p)
    p = q
    M = len(kappa)
    if ay_arr is None:
        ay_arr = np.full(M, p["ay_max"])
    k_abs = np.abs(kappa)
    t = 0.0
    v = 0.5
    lap_marks = []
    for n in range(laps * M):
        i = (i_start + n) % M
        j = (i + 1) % M
        ratio = min(0.995, (v * v) * k_abs[i] / ay_arr[i])
        ax = accel(v, p) * math.sqrt(max(0.0, 1.0 - p["acc_lat_coupling"] * ratio * ratio))
        v_next = min(v_fly[j], math.sqrt(v * v + 2.0 * ax * ds[i]))
        t += 2.0 * ds[i] / (v + v_next)
        v = v_next
        if (n + 1) % M == 0:
            lap_marks.append(t)
    return t, lap_marks
