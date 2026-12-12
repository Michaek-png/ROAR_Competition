"""make_final2.py <original submission.py> <out submission.py> --line <line.npz> [--no-reverse-launch]
Second change set for the user's submission.py (LF output): re-optimised raceline (embedded data block replaced, same format)
plus per-sector tables. Every edit must match exactly once."""
import ast
import base64
import re
import sys
import zlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

src = Path(sys.argv[1]).read_text(encoding="utf-8").replace("\r\n", "\n")
out = Path(sys.argv[2])
REV = "--no-reverse-launch" not in sys.argv
LINE = sys.argv[sys.argv.index("--line") + 1]


def sub_once(text, old, new):
    assert text.count(old) == 1, f"pattern occurs {text.count(old)} times: {old[:70]!r}"
    return text.replace(old, new)


# 0. raceline data block (identical encoder to build_submission.py, which produced every tested build)
z = np.load(LINE)
P, l_new, r_new = z["P"], z["l_new"], z["r_new"]
seg = np.roll(P, -1, axis=0) - P
s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(seg, axis=1))])
L = s[-1]
M = int(round(L / 2.0))
su = np.arange(M) * (L / M)
R = CubicSpline(s, np.vstack([P, P[:1]]), bc_type="periodic")(su)
lu = np.interp(su, s, np.append(l_new, l_new[0]))
ru = np.interp(su, s, np.append(r_new, r_new[0]))
dq = np.diff(np.round((R - R[0]) * 2000.0).astype(np.int64), axis=0)
assert np.abs(dq).max() < 32767 and M == 2798
raw = np.array([M], dtype="<u4").tobytes() + R[0].astype("<f8").tobytes() + dq.astype("<i2").tobytes()
raw += np.round(np.clip(lu, 0, 650) * 100).astype("<u2").tobytes()
raw += np.round(np.clip(ru, 0, 650) * 100).astype("<u2").tobytes()
b64 = base64.b64encode(zlib.compress(raw, 9)).decode()
block = "_MONZA_RACELINE_B64 = (\n" + "\n".join(f'    "{b64[k:k + 100]}"' for k in range(0, len(b64), 100)) + "\n)"
m = re.search(r"_MONZA_RACELINE_B64 = \((.*?)\n\)", src, re.S)
assert m and len(re.findall(r"_MONZA_RACELINE_B64 = \(", src)) == 1
src = src[:m.start()] + (
    "# Racing line, 2 m spacing, with left/right wall clearances. Second version: re-optimised on the start straight and\n"
    "# through corners 2-4 (the original line is kept at corner 1 and from corner 5 on), and moved 0.15-0.20 m off the\n"
    "# wall at the corner-5 apex and at both apexes of the final chicane.\n") + block + src[m.end():]

# 1. per-sector lateral limits
src = sub_once(src, "        self.corner_scales = []\n",
"""        # Per-sector lateral-acceleration scale (raceline index ranges): corner 1, corner 4, corner 5,
        # final chicane (continues past the finish line up to index 400)
        self.corner_scales = [(400, 640, 32.0 / 30.0), (1290, 1850, 32.0 / 30.0), (1850, 2620, 34.0 / 30.0),
                              (2620, 2798, 37.0 / 30.0), (0, 400, 37.0 / 30.0)]
""")

# 2. per-sector brake look-ahead
src = sub_once(src, "        self.t_brake_look = 0.17\n",
"""        self.t_brake_look = 0.17
        # Per-sector brake look-ahead time (raceline index ranges); t_brake_look elsewhere
        self.look_scales = [(400, 640, 0.22), (640, 820, 0.27), (820, 1850, 0.32)]
""")

# 3. handbrake limits
src = sub_once(src, "        self.hb_zero_steer = True\n",
"""        self.hb_zero_steer = True
        self.hb_off = [(2620, 2798)]  # no handbrake before the final chicane
        self.hb_max_ticks = 4         # at most this many handbrake ticks per braking event
""")

# 4. controller state
src = sub_once(src, "        self.u_prev = 0.0  # right-handed control u = -steer\n\n    def _build_track_model",
"""        self.u_prev = 0.0  # right-handed control u = -steer
        self.hb_run = 0
        self.n_step = 0

    def _build_track_model""")

# 5. handbrake-free zones (plan + controller)
src = sub_once(src, "        self.k_ahead_hb = k_ahead\n",
"""        for i0, i1 in self.hb_off:
            k_ahead[i0:i1] = 1.0
        self.k_ahead_hb = k_ahead
""")

# 6./7. look-ahead table
src = sub_once(src, "        self.v_target = v\n",
"""        self.v_target = v
        self.look_arr = np.full(M, self.t_brake_look, dtype=np.float64)
        for i0, i1, t_look in self.look_scales:
            self.look_arr[i0:i1] = t_look
""")
src = sub_once(src, "        look_brake_m = max(6.0, self.t_brake_look * v)\n",
               "        look_brake_m = max(6.0, float(self.look_arr[ci]) * v)\n")

# 8. handbrake tick cap
src = sub_once(src, "            and v > self.hb_v_min\n        ):\n            hand_brake = 1.0\n",
"""            and v > self.hb_v_min
            and self.hb_run < self.hb_max_ticks
        ):
            hand_brake = 1.0
            self.hb_run += 1
""")
src = sub_once(src, "        else:\n            hand_brake = 0.0\n",
"""        else:
            hand_brake = 0.0
            if brake < 0.05:
                self.hb_run = 0
""")

# 9. launch: reverse flag on the first two steps makes the gearbox engage first gear at once
if REV:
    src = sub_once(src, '            "reverse": 0,\n            "target_gear": 0,\n        }\n',
"""            "reverse": 1 if self.n_step < 2 else 0,
            "target_gear": 0,
        }
        self.n_step += 1
""")

# 10. the index-based tables are Monza-specific: on any other track keep the original behaviour
src = sub_once(src, "        else:\n            r = wp_locs\n",
               "        else:\n"
               "            # Unknown track: the index-based tables above are Monza-specific, fall back to the plain behaviour\n"
               "            self.corner_scales = []\n"
               "            self.look_scales = []\n"
               "            self.hb_off = []\n"
               "            self.hb_max_ticks = 10 ** 9\n"
               "            r = wp_locs\n")

out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write(src)
ast.parse(src)
print("written", out, "lines", len(src.splitlines()), "reverse launch:", REV, "| line", LINE, "M", M, "min l %.2f r %.2f" % (lu.min(), ru.min()), "b64 chars", len(b64))
