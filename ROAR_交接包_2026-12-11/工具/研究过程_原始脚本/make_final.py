"""make_final.py <original submission.py> <out submission.py> [--no-reverse-launch]
Applies the final, tested change set to the user's submission.py (LF output). Every edit must match exactly once."""
import sys
from pathlib import Path

src = Path(sys.argv[1]).read_text(encoding="utf-8").replace("\r\n", "\n")
out = Path(sys.argv[2])
REV = "--no-reverse-launch" not in sys.argv
FAST = "--fast" in sys.argv   # same code, three parameter values changed (no clearance shifts, no hb cap, no early braking at corner 1)


def sub_once(text, old, new):
    assert text.count(old) == 1, f"pattern occurs {text.count(old)} times: {old[:70]!r}"
    return text.replace(old, new)


# 1. per-sector lateral limits + raceline clearance shifts
src = sub_once(src, "        self.corner_scales = []\n",
"""        # Per-sector lateral-acceleration scale (raceline index ranges): corner 1, corner 4, corner 5, final chicane
        self.corner_scales = [(400, 640, 32.0 / 30.0), (1290, 1850, 32.0 / 30.0), (1850, 2620, 34.0 / 30.0),
                              (2620, 2798, 33.0 / 30.0), (0, 400, 33.0 / 30.0)]
        # Move the raceline sideways, away from the left wall, where it grazes it (corner 5 and the final chicane):
        # (first idx, last idx, metres, ramp-in points, ramp-out points)
        self.line_shifts = [(1927, 1937, 0.15, 30, 16), (2722, 2734, 0.20, 30, 12)]
""")

# 2. per-sector brake look-ahead
src = sub_once(src, "        self.t_brake_look = 0.17\n",
"""        self.t_brake_look = 0.17
        # Per-sector brake look-ahead time (raceline index ranges); t_brake_look elsewhere
        self.look_scales = [(400, 640, 0.22), (640, 1850, 0.27)]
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

# 5. apply the raceline shifts right after decoding
src = sub_once(src, "            r, l_clr, r_clr = _decode_raceline(_MONZA_RACELINE_B64)\n",
"""            r, l_clr, r_clr = _decode_raceline(_MONZA_RACELINE_B64)
            if self.line_shifts:
                seg0 = np.roll(r, -1, axis=0) - r
                left0 = np.column_stack([-seg0[:, 1], seg0[:, 0]]) / np.maximum(np.linalg.norm(seg0, axis=1), 1e-6)[:, None]
                d = np.zeros(len(r), dtype=np.float64)
                for c0, c1, delta, rise, fall in self.line_shifts:
                    for i in range(c0 - rise, c1 + fall + 1):
                        if i < c0:
                            w = 0.5 * (1.0 - math.cos(math.pi * (i - (c0 - rise)) / rise))
                        elif i <= c1:
                            w = 1.0
                        else:
                            w = 0.5 * (1.0 + math.cos(math.pi * (i - c1) / fall))
                        d[i % len(r)] += delta * w
                r = r - d[:, None] * left0  # delta > 0: away from the left-side wall
                l_clr = l_clr + d
                r_clr = r_clr - d
""")

# 6. handbrake-free zones (plan + controller)
src = sub_once(src, "        self.k_ahead_hb = k_ahead\n",
"""        for i0, i1 in self.hb_off:
            k_ahead[i0:i1] = 1.0
        self.k_ahead_hb = k_ahead
""")

# 7./8. look-ahead table
src = sub_once(src, "        self.v_target = v\n",
"""        self.v_target = v
        self.look_arr = np.full(M, self.t_brake_look, dtype=np.float64)
        for i0, i1, t_look in self.look_scales:
            self.look_arr[i0:i1] = t_look
""")
src = sub_once(src, "        look_brake_m = max(6.0, self.t_brake_look * v)\n",
               "        look_brake_m = max(6.0, float(self.look_arr[ci]) * v)\n")

# 9. handbrake tick cap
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

# 10. launch: reverse flag on the first two steps makes the gearbox engage first gear at once
if REV:
    src = sub_once(src, '            "reverse": 0,\n            "target_gear": 0,\n        }\n',
"""            "reverse": 1 if self.n_step < 2 else 0,
            "target_gear": 0,
        }
        self.n_step += 1
""")

# The index-based tables are Monza-specific: on any other track keep the original behaviour.
src = sub_once(src, "        else:\n            r = wp_locs\n",
               "        else:\n"
               "            # Unknown track: the index-based tables above are Monza-specific, fall back to the plain behaviour\n"
               "            self.corner_scales = []\n"
               "            self.look_scales = []\n"
               "            self.hb_off = []\n"
               "            self.hb_max_ticks = 10 ** 9\n"
               "            r = wp_locs\n")

if FAST:
    src = sub_once(src, "        self.line_shifts = [(1927, 1937, 0.15, 30, 16), (2722, 2734, 0.20, 30, 12)]\n", "        self.line_shifts = []\n")
    src = sub_once(src, "        self.look_scales = [(400, 640, 0.22), (640, 1850, 0.27)]\n", "        self.look_scales = [(640, 1850, 0.27)]\n")
    src = sub_once(src, "        self.hb_max_ticks = 4         # at most", "        self.hb_max_ticks = 99        # at most")

out.parent.mkdir(parents=True, exist_ok=True)
with open(out, "w", encoding="utf-8", newline="\n") as f:
    f.write(src)
import ast
ast.parse(src)
print("written", out, "lines", len(src.splitlines()), "reverse launch:", REV)
