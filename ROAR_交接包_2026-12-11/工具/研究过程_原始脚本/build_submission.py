"""Build a TEST copy of submission.py (in the scratchpad, never in the repo) with
  - an optional new raceline (from an optimiser output npz), re-encoded in the same embedded format
  - an optional drag-aware speed cap replacing the original friction-circle profile.

usage: build_submission.py <orig submission.py> <out dir> [--line opt.npz] [--plan drag] [--set name=value ...]
"""
import base64
import re
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

args = sys.argv[1:]
src_path, out_dir = args[0], Path(args[1])
line_npz = None
plan = "orig"
sets = {}
prestage = None
revstart = 0
revbrake = None
looks = None
hboff = None
hbcap = None
i = 2
while i < len(args):
    if args[i] == "--line":
        line_npz = args[i + 1]
        i += 2
    elif args[i] == "--plan":
        plan = args[i + 1]
        i += 2
    elif args[i] == "--prestage":
        prestage = args[i + 1]
        i += 2
    elif args[i] == "--revstart":
        revstart = int(args[i + 1])
        i += 2
    elif args[i] == "--revbrake":
        revbrake = args[i + 1]   # "swap" = reverse instead of handbrake, "both" = reverse + handbrake
        i += 2
    elif args[i] == "--looks":
        looks = args[i + 1]   # python list literal of (i0, i1, t_look)
        i += 2
    elif args[i] == "--hbcap":
        hbcap = int(args[i + 1])   # max consecutive handbrake ticks per braking event
        i += 2
    elif args[i] == "--hboff":
        hboff = args[i + 1]   # python list literal of (i0, i1) raceline index ranges where the handbrake boost is disabled
        i += 2
    elif args[i] == "--set":
        k, v = args[i + 1].split("=")
        sets[k] = v
        i += 2
    else:
        raise SystemExit(f"bad arg {args[i]}")

src = Path(src_path).read_text(encoding="utf-8")


def sub_once(text, old, new):
    assert text.count(old) == 1, f"pattern occurs {text.count(old)} times: {old[:60]!r}"
    return text.replace(old, new)


if line_npz:
    z = np.load(line_npz)
    P, l_new, r_new = z["P"], z["l_new"], z["r_new"]
    M0 = len(P)
    seg = np.roll(P, -1, axis=0) - P
    d = np.linalg.norm(seg, axis=1)
    s = np.concatenate([[0.0], np.cumsum(d)])  # length M0+1, s[-1] = L
    L = s[-1]
    M = int(round(L / 2.0))
    su = np.arange(M) * (L / M)
    Pc = np.vstack([P, P[:1]])
    cs = CubicSpline(s, Pc, bc_type="periodic")
    R = cs(su)
    lu = np.interp(su, s, np.append(l_new, l_new[0]))
    ru = np.interp(su, s, np.append(r_new, r_new[0]))
    q = np.round((R - R[0]) * 2000.0).astype(np.int64)
    dq = np.diff(q, axis=0)
    assert np.abs(dq).max() < 32767
    raw = np.array([M], dtype="<u4").tobytes() + R[0].astype("<f8").tobytes() + dq.astype("<i2").tobytes()
    raw += np.round(np.clip(lu, 0, 650) * 100).astype("<u2").tobytes()
    raw += np.round(np.clip(ru, 0, 650) * 100).astype("<u2").tobytes()
    b64 = base64.b64encode(zlib.compress(raw, 9)).decode()
    lines = [b64[k:k + 100] for k in range(0, len(b64), 100)]
    block = "_MONZA_RACELINE_B64 = (\n" + "\n".join(f'    "{ln}"' for ln in lines) + "\n)"
    m = re.search(r"_MONZA_RACELINE_B64 = \((.*?)\n\)", src, re.S)
    assert m
    src = src[:m.start()] + block + src[m.end():]
    print(f"raceline replaced: M={M} L={L:.1f} spacing={L/M:.4f} min l={lu.min():.2f} min r={ru.min():.2f} b64 chars={len(b64)}")

if plan == "drag":
    # parameters
    src = sub_once(src, "        self.corner_scales = []\n",
                   "        self.corner_scales = []\n"
                   "        self.dk2 = 0.0030\n"
                   "        self.dk4 = 1.5e-5\n"
                   "        self.drag_plan_gain = 0.85\n"
                   "        self.ay_drag_cap = 28.0\n")
    old = ("                ax_brk = a_brk_cap * math.sqrt(max(0.0, 1.0 - ratio * ratio))\n")
    new = ("                ax_brk = a_brk_cap * math.sqrt(max(0.0, 1.0 - ratio * ratio))\n"
           "                ay_d = min(ay_used, self.ay_drag_cap)\n"
           "                ax_brk += self.drag_plan_gain * (self.dk2 * ay_d * ay_d + self.dk4 * ay_d ** 4)\n")
    src = sub_once(src, old, new)
    # the forward (acceleration) pass of the original only lowers v_target where the car is engine limited;
    # the car is at full throttle there anyway, so keep it (harmless).
    print("plan: drag-aware backward pass")

for k, v in sets.items():
    pat = re.compile(rf"(        self\.{re.escape(k)} = )([^\n]+)\n")
    ms = pat.findall(src)
    assert len(ms) == 1, f"{k}: {len(ms)} matches"
    src = pat.sub(lambda mo: f"{mo.group(1)}{v}\n", src)
    print(f"set self.{k} = {v}")

if prestage:
    # TEST ONLY (rules question): apply a control in the constructor so it is held during the runner's 20 pre-roll ticks
    th, br, hbk = prestage.split(",")
    src = sub_once(src, "        self.u_prev = 0.0  # right-handed control u = -steer\n",
                   "        self.u_prev = 0.0  # right-handed control u = -steer\n"
                   "        try:\n"
                   f"            _c = self.vehicle.apply_action({{\"throttle\": {th}, \"steer\": 0.0, \"brake\": {br}, \"hand_brake\": {hbk}, \"reverse\": 0, \"target_gear\": 0}})\n"
                   "            _c.send(None)\n"
                   "        except StopIteration:\n"
                   "            pass\n")
    print("prestage control inserted:", prestage)

if looks:
    # per-sector brake look-ahead time (raceline index ranges)
    src = sub_once(src, "        self.t_brake_look = 0.17\n", "        self.t_brake_look = 0.17\n" f"        self.look_scales = {looks}\n")
    src = sub_once(src, "        self.v_target = v\n",
                   "        self.v_target = v\n"
                   "        self.look_arr = np.full(M, self.t_brake_look, dtype=np.float64)\n"
                   "        for i0, i1, tl in self.look_scales:\n"
                   "            self.look_arr[i0:i1] = tl\n")
    src = sub_once(src, "        look_brake_m = max(6.0, self.t_brake_look * v)\n", "        look_brake_m = max(6.0, float(self.look_arr[ci]) * v)\n")
    print("look table inserted:", looks)

if hboff:
    # no handbrake boost (plan + controller) inside the given raceline index ranges
    src = sub_once(src, "        self.hb_zero_steer = True\n", "        self.hb_zero_steer = True\n" f"        self.hb_off = {hboff}\n")
    src = sub_once(src, "        self.k_ahead_hb = k_ahead\n",
                   "        for i0, i1 in self.hb_off:\n"
                   "            k_ahead[i0:i1] = 1.0\n"
                   "        self.k_ahead_hb = k_ahead\n")
    print("hb_off inserted:", hboff)

if hbcap is not None:
    src = sub_once(src, "        self.hb_zero_steer = True\n", "        self.hb_zero_steer = True\n" f"        self.hb_max_ticks = {hbcap}\n")
    src = sub_once(src,
                   "            and v > self.hb_v_min\n        ):\n            hand_brake = 1.0\n",
                   "            and v > self.hb_v_min\n            and self._hb_run < self.hb_max_ticks\n        ):\n            hand_brake = 1.0\n            self._hb_run += 1\n")
    src = sub_once(src,
                   "        else:\n            hand_brake = 0.0\n",
                   "        else:\n            hand_brake = 0.0\n            if brake < 0.05:\n                self._hb_run = 0\n")
    src = sub_once(src, "        self.u_prev = u_cmd\n        steer = -u_cmd", "        self.u_prev = u_cmd\n        if not hasattr(self, \"_hb_run\"):\n            self._hb_run = 0\n        steer = -u_cmd")
    print("hb cap inserted:", hbcap)

if revbrake:
    # straight-line braking boost by selecting reverse gear (4-wheel engine braking) instead of / in addition to the handbrake
    src = sub_once(src, "        # Safe straight-line handbrake boost (ONLY while > hb_lead_pts before corner turn-in!)\n",
                   "        # Safe straight-line handbrake boost (ONLY while > hb_lead_pts before corner turn-in!)\n"
                   "        rev_brake = 0\n")
    hbv = "0.0" if revbrake == "swap" else "1.0"
    src = sub_once(src, "            hand_brake = 1.0\n            if self.hb_zero_steer:\n",
                   f"            hand_brake = {hbv}\n            rev_brake = 1\n            if self.hb_zero_steer:\n")
    src = sub_once(src, '            "reverse": 0,\n', '            "reverse": rev_brake,\n')
    print("revbrake inserted:", revbrake)

if revstart:
    # launch: select reverse for the first N control ticks at standstill so CARLA engages 1st gear immediately afterwards
    src = sub_once(src, '            "target_gear": 0,\n        }\n',
                   '            "target_gear": 0,\n        }\n'
                   '        k_tick = getattr(self, "_k_tick", 0)\n'
                   f'        if k_tick < {revstart}:\n'
                   '            control["reverse"] = 1\n'
                   '        self._k_tick = k_tick + 1\n')
    print("revstart inserted:", revstart)

out_dir.mkdir(parents=True, exist_ok=True)
(out_dir / "submission.py").write_text(src, encoding="utf-8", newline="\n")
# infrastructure + runner are imported from the real repo dir by the harness; nothing else is written here
print("written", out_dir / "submission.py")
