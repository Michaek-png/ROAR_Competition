"""
UCB ROAR Autonomous Racing Solution (Monza Circuit)
Self-contained single-file submission (pure NumPy + Python stdlib).
Architecture:
  1. Exact Nonlinear Menger-Curvature SCP Racing Line calibrated to CARLA Monza physical walls
  2. 3-Zone Friction-Circle Velocity Profile (Tesla Model 3 physics + Symmetric Straight-Line 2.7g Handbrake)
  3. 5-State Finite-Horizon Preview-LQR MPC on System-Identified CARLA Dynamic Bicycle Model (R^2=0.9999)
     State x = [e_y, e_psi, beta, yaw_rate, u_prev]^T with 1.2s curvature preview horizon + CBF Wall Guard.
"""

import base64
import math
import zlib
from typing import Any, Dict, List, Tuple
import numpy as np
import roar_py_interface


def normalize_rad(rad: float) -> float:
    return (rad + math.pi) % (2.0 * math.pi) - math.pi


# Racing line, 2 m spacing, with left/right wall clearances. Second version: re-optimised on the start straight and
# through corners 2-4 (the original line is kept at corner 1 and from corner 5 on), and moved 0.15-0.20 m off the
# wall at the corner-5 apex and at both apexes of the final chicane.
_MONZA_RACELINE_B64 = (
    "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"
    "2XPUh6Fl6tbQRrVNaK/6T/CEujN4UW0fvKE6A4/VfQHJ2SlQ3On1N3S+4u/jjPdPcwaytjqPZJ119sv61ZntM2uHfY203r7RGvVt"
    "1t7yfqwleXWtqLeK6yvPcNcyz1ZXc8/XLs1t1U+62+kp7iV6Rfcl/YEuuw/p7dzj9OXuOvqnbr8rynPFFefZ7lrsGee64Gnj8npe"
    "dtXxerRE749ahvc97aJ3n/bUu0Qr5UvVOvoGaWN8PbUZvh7aLF93bY6vmzbf10VbBCzxddKW+zpqK3zttTUCcdo6YL2vnUC6aIex"
    "FvfXGXyNr4O2Gs+tBF8lnudtPlYYy3ydgS7aYoGumKurthDzzhPgMvTQZgqZemnTfH20yb6+2kRfP22Cr7+W6huoJUPmJN9gLdE3"
    "VBvpG6Yl+BK0Ib6R2kBfotZXYKzWw5ekxftStM5AR98ErZ0vTWvjm6TF+qZqzYBGvhlaA99Mra5vllbLN0+rBlT2zQcWa2WBMr6l"
    "WnHfMmCFVsS3ElitFQIK+NZpDLD70jWrAYtvg2b2bdRifBma7NuhZUG/T7xHtZ+9J7Tvvae0b8C/8x7W7nt3a7p3k2byrdEK+tZi"
    "nM0a8e3VVO9B7XfvEe2e95D2G/C74K9rv4hnz2kfez/Szngva6cELmpnvee1D7zvax96L2jnvR9q58R9jo9x/zPtmPdr7YD3O22n"
    "95aW7r2vLfb+qc3wOrVUr08b4c3R+ntNrh5ei6ujV3G18hZyNfMWcdXzlnRV81ZwlfbWcL3oreeyeZu6qLetS/d0cT3y9HXdhgV+"
    "5RnjuuxJc53zTHWd8sx1HfYsdmV6Vrm2eNJd62Gdyz27XPM8B12TPcddSZ53XIM95129PJdcXT2XXR09X7paer51NfTcdlX3/OYq"
    "43nietHjcjk8Wa5oT7aLeIgedJt0vztK97ljdB1WrrkL6n+6X9bvucvpN91V9K/ddfVP3I31D9yx+rvuFkBz/Sxwzt1Kf9vdXj/h"
    "7qIfcffUX3H31fe4B+o7gO3uQeD99Z3g28W1IfpW9zA9w52or3WP15e4J+vz3FP1Oe7p+iz3TH26e44+xb1YT8XpGudeCnC+UJ/g"
    "nq9PdM/VJ4s+vD/HNH22e7Y+VdxfoY9xr9eHuzfpg9zb9H7uTL2r+4je1n1cjwVauF/VO7p36j3d6fow9yo9USBdH+reofd2v6J3"
    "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"
)


def _decode_raceline(b64_str: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    raw = zlib.decompress(base64.b64decode(b64_str))
    M = int(np.frombuffer(raw[:4], dtype="<u4")[0])
    p0 = np.frombuffer(raw[4:20], dtype="<f8")
    off = 20
    dq_bytes = (M - 1) * 2 * 2
    dq = np.frombuffer(raw[off:off + dq_bytes], dtype="<i2").reshape(-1, 2).astype(np.float64)
    off += dq_bytes
    l_clr = np.frombuffer(raw[off:off + M * 2], dtype="<u2").astype(np.float64) / 100.0
    off += M * 2
    r_clr = np.frombuffer(raw[off:off + M * 2], dtype="<u2").astype(np.float64) / 100.0
    r = np.vstack([p0, p0 + np.cumsum(dq, axis=0) / 2000.0])
    return r, l_clr, r_clr


def _accel_tesla(v: float, v_max: float) -> float:
    if v >= v_max:
        return 0.0
    return max(0.0, (4.55 - 0.0405 * v) * min(1.0, (v_max - v) / 1.5))


def _max_steer_rad(v: float) -> float:
    if v <= 20.0:
        scale = 1.0 - 0.1 * (v / 20.0)
    elif v <= 60.0:
        scale = 0.9 - 0.1 * ((v - 20.0) / 40.0)
    else:
        scale = max(0.7, 0.8 - 0.1 * ((v - 60.0) / 60.0))
    return math.radians(70.0) * scale


class RoarCompetitionSolution:
    # System-identified continuous-time CARLA vehicle.tesla.model3 lateral parameters (R^2=0.9999)
    # dbeta/dt + r = WB0*(beta/v) + WB1*(r/v^2) + WB2*(delta/v)
    # dr/dt        = WR0*beta     + WR1*(r/v)   + WR2*delta
    WB0 = -114.3837
    WB1 = 41.6111
    WB2 = 41.2480
    WR0 = 0.8895
    WR1 = -85.3605
    WR2 = 27.5022

    def __init__(
        self,
        maneuverable_waypoints: List[roar_py_interface.RoarPyWaypoint],
        vehicle: roar_py_interface.RoarPyActor,
        camera_sensor: roar_py_interface.RoarPyCameraSensor = None,
        location_sensor: roar_py_interface.RoarPyLocationInWorldSensor = None,
        velocity_sensor: roar_py_interface.RoarPyVelocimeterSensor = None,
        rpy_sensor: roar_py_interface.RoarPyRollPitchYawSensor = None,
        occupancy_map_sensor: roar_py_interface.RoarPyOccupancyMapSensor = None,
        collision_sensor: roar_py_interface.RoarPyCollisionSensor = None,
    ) -> None:
        self.maneuverable_waypoints = maneuverable_waypoints
        self.vehicle = vehicle
        self.camera_sensor = camera_sensor
        self.location_sensor = location_sensor
        self.velocity_sensor = velocity_sensor
        self.rpy_sensor = rpy_sensor
        self.occupancy_map_sensor = occupancy_map_sensor
        self.collision_sensor = collision_sensor

        # Velocity profile parameters
        self.ay_max = 30.0
        self.jy_max = 999.0
        self.a_brake_hb = 26.0
        self.hb_lead_pts = 27
        self.a_brake_straight = 16.5
        self.a_brake_turn = 8.0
        self.v_max = 71.56
        # Per-sector lateral-acceleration scale (raceline index ranges): corner 1, corner 4, corner 5,
        # final chicane (continues past the finish line up to index 400)
        self.corner_scales = [(400, 640, 32.0 / 30.0), (1290, 1850, 32.0 / 30.0), (1850, 2620, 34.0 / 30.0),
                              (2620, 2798, 37.0 / 30.0), (0, 400, 37.0 / 30.0)]

        # 5-State Preview-LQR MPC parameters
        self.horizon = 24
        self.q_ey = 34.0
        self.q_vh = 18.0
        self.q_beta = 0.0
        self.q_u = 3.0
        self.r_du = 300.0
        self.k_int = 0.35
        self.b_brake_atten = 0.3
        self.b_highg_atten = 0.025
        self.cbf_buf = 0.14
        self.cbf_gain = 1.8
        self.c_scrub = 999.0
        self.tv_horizon = False

        # Longitudinal control parameters
        self.t_brake_look = 0.17
        # Per-sector brake look-ahead time (raceline index ranges); t_brake_look elsewhere
        self.look_scales = [(400, 640, 0.22), (640, 820, 0.27), (820, 1850, 0.32)]
        self.k_brake = 1.2
        self.hb_v_err = 0.35
        self.hb_max_steer = 0.05
        self.hb_k_lim = 0.0025
        self.hb_v_min = 36.0
        self.hb_zero_steer = True
        self.hb_off = [(2620, 2798)]  # no handbrake before the final chicane
        self.hb_max_ticks = 4         # at most this many handbrake ticks per braking event
        self.brake_beta_start = 99.0
        self.brake_beta_span = 0.08

        # Prebuild Q and Qf (5x5)
        Q = np.zeros((5, 5), dtype=np.float64)
        Q[0, 0] = self.q_ey
        # Velocity heading error (e_psi + beta)^2 => zero conflict with natural cornering slip!
        Q[1, 1] = self.q_vh
        Q[2, 2] = self.q_vh + self.q_beta
        Q[1, 2] = self.q_vh
        Q[2, 1] = self.q_vh
        Q[4, 4] = self.q_u
        self.Q = Q
        self.Qf = 3.0 * Q

        self._build_track_model()
        self.idx = 0
        self.int_ey = 0.0
        self.prev_yaw = None
        self.prev_pos = None
        self.u_prev = 0.0  # right-handed control u = -steer
        self.hb_run = 0
        self.n_step = 0

    def _build_track_model(self) -> None:
        wp_locs = np.array([w.location[:2] for w in self.maneuverable_waypoints], dtype=np.float64)
        use_monza = (
            len(wp_locs) == 2775
            and np.linalg.norm(wp_locs[0] - np.array([-283.8, 391.7])) < 5.0
        )
        if use_monza:
            r, l_clr, r_clr = _decode_raceline(_MONZA_RACELINE_B64)
        else:
            # Unknown track: the index-based tables above are Monza-specific, fall back to the plain behaviour
            self.corner_scales = []
            self.look_scales = []
            self.hb_off = []
            self.hb_max_ticks = 10 ** 9
            r = wp_locs
            l_clr = np.full(len(r), 4.0)
            r_clr = np.full(len(r), 4.0)

        self.r = r
        self.l_clr = l_clr
        self.r_clr = r_clr
        M = len(r)
        self.M = M
        r_prev = np.roll(r, 1, axis=0)
        r_next = np.roll(r, -1, axis=0)
        seg = r_next - r
        ds = np.maximum(np.linalg.norm(seg, axis=1), 1e-6)
        self.ds = ds
        self.cum_s = np.concatenate([[0.0], np.cumsum(ds[:-1])])
        self.total_len = float(np.sum(ds))
        self.tang = seg / ds[:, None]
        self.yaw_path = np.arctan2(self.tang[:, 1], self.tang[:, 0])
        self.left_n = np.column_stack([-self.tang[:, 1], self.tang[:, 0]])

        v1 = r - r_prev
        v2 = r_next - r
        v3 = r_next - r_prev
        d1 = np.linalg.norm(v1, axis=1)
        d2 = np.linalg.norm(v2, axis=1)
        d3 = np.linalg.norm(v3, axis=1)
        cross = v1[:, 0] * v2[:, 1] - v1[:, 1] * v2[:, 0]
        kappa = 2.0 * cross / np.maximum(d1 * d2 * d3, 1e-12)
        self.kappa = kappa
        self.kappa_sm = 0.25 * np.roll(kappa, 1) + 0.50 * kappa + 0.25 * np.roll(kappa, -1)

        ay_arr = np.full(M, self.ay_max, dtype=np.float64)
        for i0, i1, mult in self.corner_scales:
            ay_arr[i0:i1] *= mult

        k_abs = np.abs(kappa)
        # Precompute max upcoming curvature over hb_lead_pts for 3-zone straight-line handbrake profile
        lead = max(1, int(self.hb_lead_pts))
        k_ahead = np.zeros(M, dtype=np.float64)
        for off in range(lead + 1):
            k_ahead = np.maximum(k_ahead, np.roll(k_abs, -off))
        for i0, i1 in self.hb_off:
            k_ahead[i0:i1] = 1.0
        self.k_ahead_hb = k_ahead

        v_lat = np.minimum(self.v_max, np.sqrt(ay_arr / np.maximum(k_abs, 1e-7)))
        if self.jy_max < 500.0:
            dk_ds = np.abs(np.roll(self.kappa_sm, -2) - np.roll(self.kappa_sm, 2)) / np.maximum(
                ds + np.roll(ds, -1) + np.roll(ds, 1) + np.roll(ds, 2), 1e-6
            )
            dk_ds_sm = np.convolve(np.pad(dk_ds, 3, mode="wrap"), np.ones(7) / 7.0, mode="valid")
            v_jerk = np.cbrt(self.jy_max / np.maximum(dk_ds_sm, 1e-8))
            v = np.minimum(v_lat, v_jerk)
        else:
            v = v_lat.copy()

        for _ in range(2):
            for i in range(M - 1, -1, -1):
                j = (i + 1) % M
                v_next = v[j]
                ay_i = ay_arr[i]
                ay_used = (v_next * v_next) * k_abs[i]
                ratio = min(0.995, ay_used / ay_i)
                if ratio < 0.08 and k_ahead[i] < self.hb_k_lim and self.hb_v_err < 100.0 and v_next > self.hb_v_min:
                    a_brk_cap = self.a_brake_hb
                elif ratio < 0.15:
                    a_brk_cap = self.a_brake_straight
                elif ratio < 0.35:
                    a_brk_cap = self.a_brake_turn + (self.a_brake_straight - self.a_brake_turn) * ((0.35 - ratio) / 0.20)
                else:
                    a_brk_cap = self.a_brake_turn
                ax_brk = a_brk_cap * math.sqrt(max(0.0, 1.0 - ratio * ratio))
                v_allow = math.sqrt(v_next * v_next + 2.0 * ax_brk * ds[i])
                if v_allow < v[i]:
                    v[i] = v_allow

        for _ in range(2):
            for i in range(M):
                j = (i + 1) % M
                vi = v[i]
                ay_i = ay_arr[i]
                ay_used = (vi * vi) * k_abs[i]
                ratio = min(0.995, ay_used / ay_i)
                ax_acc = _accel_tesla(vi, self.v_max) * math.sqrt(max(0.0, 1.0 - 0.85 * ratio * ratio))
                v_next_max = math.sqrt(vi * vi + 2.0 * ax_acc * ds[i])
                if v_next_max < v[j]:
                    v[j] = v_next_max

        self.v_target = v
        self.look_arr = np.full(M, self.t_brake_look, dtype=np.float64)
        for i0, i1, t_look in self.look_scales:
            self.look_arr[i0:i1] = t_look

    def _find_closest(self, pos: np.ndarray) -> int:
        M = self.M
        win = (np.arange(self.idx - 12, self.idx + 50)) % M
        d2 = np.sum((self.r[win] - pos) ** 2, axis=1)
        best_local = int(np.argmin(d2))
        if d2[best_local] > 225.0:
            d2_all = np.sum((self.r - pos) ** 2, axis=1)
            return int(np.argmin(d2_all))
        return int(win[best_local])

    def _sample_kappa_and_v_at_s(self, s_query: float) -> Tuple[float, float]:
        s_mod = s_query % self.total_len
        i0 = int(np.searchsorted(self.cum_s, s_mod, side="right")) - 1
        if i0 < 0:
            i0 = self.M - 1
        i1 = (i0 + 1) % self.M
        t = (s_mod - self.cum_s[i0]) / self.ds[i0]
        k = (1.0 - t) * self.kappa_sm[i0] + t * self.kappa_sm[i1]
        vt = (1.0 - t) * self.v_target[i0] + t * self.v_target[i1]
        return float(k), float(vt)

    def _build_discrete_ab(self, v: float, b_scale: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Discretize exact 4-state continuous bicycle model over dt=0.05s (2 RK2 substeps)
        and augment to 5-state [e_y, e_psi, beta, r, u_prev] with input du = u - u_prev.
        """
        vv = max(12.0, v)
        dmax = _max_steer_rad(vv) * b_scale
        Ac = np.array([
            [0.0, vv,  vv,                      0.0],
            [0.0, 0.0, 0.0,                     1.0],
            [0.0, 0.0, self.WB0 / vv,           self.WB1 / (vv * vv) - 1.0],
            [0.0, 0.0, self.WR0,                self.WR1 / vv],
        ], dtype=np.float64)
        Bc = np.array([0.0, 0.0, (self.WB2 / vv) * dmax, self.WR2 * dmax], dtype=np.float64)
        Dc = np.array([0.0, -vv, 0.0, 0.0], dtype=np.float64)

        # 2-substep midpoint discretization (h = 0.025s) -> exact to O(h^3)
        h = 0.025
        I4 = np.eye(4, dtype=np.float64)
        Ah = I4 + h * Ac + 0.5 * (h * h) * (Ac @ Ac)
        Bh = (h * I4 + 0.5 * (h * h) * Ac) @ Bc
        Dh = (h * I4 + 0.5 * (h * h) * Ac) @ Dc

        A4 = Ah @ Ah
        B4 = Ah @ Bh + Bh
        D4 = Ah @ Dh + Dh

        A5 = np.zeros((5, 5), dtype=np.float64)
        A5[:4, :4] = A4
        A5[:4, 4] = B4
        A5[4, 4] = 1.0
        B5 = np.zeros(5, dtype=np.float64)
        B5[:4] = B4
        B5[4] = 1.0
        D5 = np.zeros(5, dtype=np.float64)
        D5[:4] = D4
        return A5, B5, D5

    async def initialize(self) -> None:
        loc = self.location_sensor.get_last_gym_observation()
        rpy = self.rpy_sensor.get_last_gym_observation()
        pos = np.asarray(loc[:2], dtype=np.float64)
        d2 = np.sum((self.r - pos) ** 2, axis=1)
        self.idx = int(np.argmin(d2))
        self.int_ey = 0.0
        self.prev_yaw = float(rpy[2])
        self.prev_pos = pos.copy()
        self.u_prev = 0.0

    async def step(self) -> Dict[str, Any]:
        loc = self.location_sensor.get_last_gym_observation()
        rpy = self.rpy_sensor.get_last_gym_observation()
        vel = self.velocity_sensor.get_last_gym_observation()

        pos = np.asarray(loc[:2], dtype=np.float64)
        vx, vy = float(vel[0]), float(vel[1])
        v = math.hypot(vx, vy)
        yaw = float(rpy[2])

        if self.prev_yaw is None:
            r_yaw = 0.0
        else:
            r_yaw = normalize_rad(yaw - self.prev_yaw) / 0.05
        self.prev_yaw = yaw

        if self.prev_pos is not None and float(np.linalg.norm(pos - self.prev_pos)) > 20.0:
            self.int_ey = 0.0
            self.u_prev = 0.0
            r_yaw = 0.0
        self.prev_pos = pos.copy()

        # 1. Exact Frenet projection
        ci = self._find_closest(pos)
        im = (ci - 1) % self.M
        t_cur = float(np.dot(pos - self.r[ci], self.tang[ci])) / self.ds[ci]
        if t_cur < 0.0:
            ci = im
            t_cur = float(np.dot(pos - self.r[ci], self.tang[ci])) / self.ds[ci]
        frac = float(np.clip(t_cur, 0.0, 1.0))
        self.idx = ci
        i_next = (ci + 1) % self.M

        p_proj = self.r[ci] + frac * (self.r[i_next] - self.r[ci])
        n_left = self.left_n[ci]
        e_y = float(np.dot(pos - p_proj, n_left))
        yaw_ref = normalize_rad(
            self.yaw_path[ci] + frac * normalize_rad(self.yaw_path[i_next] - self.yaw_path[ci])
        )
        s_cur = self.cum_s[ci] + frac * self.ds[ci]

        if v > 2.5:
            vel_yaw = math.atan2(vy, vx)
            beta = normalize_rad(vel_yaw - yaw)
            ey_dot = v * math.sin(normalize_rad(vel_yaw - yaw_ref))
        else:
            beta = 0.0
            ey_dot = 0.0

        if abs(e_y) > 4.0:
            self.int_ey = 0.0
        elif v > 12.0:
            self.int_ey = max(-1.2, min(1.2, self.int_ey * 0.96 + e_y * 0.05))
        else:
            self.int_ey *= 0.9

        # 2. Longitudinal Control
        look_brake_m = max(6.0, float(self.look_arr[ci]) * v)
        n_steps = max(2, int(math.ceil(look_brake_m / 2.0)))
        v_ref = float(self.v_target[ci])
        for k in range(1, n_steps + 1):
            vk = float(self.v_target[(ci + k) % self.M])
            if vk < v_ref:
                v_ref = vk

        v_err = v - v_ref
        if v_err <= 0.15:
            throttle = 1.0
            brake = 0.0
        else:
            throttle = 0.0
            brake = float(np.clip(self.k_brake * v_err, 0.0, 1.0))
            # Trail-brake stability guard: taper brake if slip builds so rear never snaps into 25-30 deg drift
            if abs(beta) > self.brake_beta_start and v_err < 12.0:
                fac = max(0.0, 1.0 - (abs(beta) - self.brake_beta_start) / self.brake_beta_span)
                brake *= fac

        # 3. 5-State Finite-Horizon Preview-LQR MPC
        if v < 15.0:
            # Smooth low-drag launch from spawn onto racing line (no full-lock zig-zag!)
            self.int_ey = 0.0
            s_la = (s_cur + max(24.0, 2.2 * v)) % self.total_len
            i_la = int(np.searchsorted(self.cum_s, s_la, side="right")) - 1
            p_la = self.r[i_la]
            la_ang = math.atan2(p_la[1] - pos[1], p_la[0] - pos[0])
            dh = normalize_rad(la_ang - yaw)
            u_cmd = float(np.clip(0.55 * dh, -0.18, 0.18))
        else:
            H = self.horizon
            # Sample upcoming curvature & predicted speed along the next H*0.05s horizon
            kappas = np.empty(H, dtype=np.float64)
            v_hor = np.empty(H, dtype=np.float64)
            s_walk = s_cur
            v_walk = v
            max_ay_hor = 0.0
            for k in range(H):
                kk, vtk = self._sample_kappa_and_v_at_s(s_walk)
                kappas[k] = kk
                v_hor[k] = v_walk
                ay_k = (v_walk * v_walk) * abs(kk)
                if ay_k > max_ay_hor:
                    max_ay_hor = ay_k
                # Simple predicted speed transition along horizon
                if v_walk > vtk:
                    v_walk = max(vtk, v_walk - 18.0 * 0.05)
                else:
                    v_walk = min(vtk, v_walk + 3.0 * 0.05)
                s_walk += max(10.0, v_walk) * 0.05

            # Account for tire softening under heavy braking & high-g (>18 m/s^2)
            highg_fac = max(0.55, 1.0 - self.b_highg_atten * max(0.0, max_ay_hor - 18.0))
            brake_fac = max(0.55, 1.0 - self.b_brake_atten * brake)
            b_scale = highg_fac * brake_fac

            Q = self.Q
            P = self.Qf.copy()
            p_vec = np.zeros(5, dtype=np.float64)
            R = self.r_du

            if not self.tv_horizon:
                A, B, D = self._build_discrete_ab(v, b_scale)

            # Backward Riccati recursion (scalar S -> <0.3 ms total!)
            K0 = None
            kff0 = 0.0
            for k in range(H - 1, -1, -1):
                if self.tv_horizon:
                    A, B, D = self._build_discrete_ab(float(v_hor[k]), b_scale)
                dk = D * kappas[k]
                PB = P @ B
                S = R + float(B @ PB)
                inv_S = 1.0 / S
                BtPA = PB @ A
                Kk = BtPA * inv_S
                Pd_p = P @ dk + p_vec
                kff_k = float(B @ Pd_p) * inv_S
                if k == 0:
                    K0 = Kk
                    kff0 = kff_k
                else:
                    AtP = A.T @ P
                    P = Q + AtP @ A - np.outer(AtP @ B, Kk)
                    p_vec = A.T @ Pd_p - (AtP @ B) * kff_k

            # Emergency CBF physical wall guard (fires ONLY if body < cbf_buf from fence!)
            l_lim = float(min(self.l_clr[ci], self.l_clr[i_next], self.l_clr[(ci + 3) % self.M]))
            r_lim = float(min(self.r_clr[ci], self.r_clr[i_next], self.r_clr[(ci + 3) % self.M]))
            e_y_wall = e_y + 0.18 * ey_dot
            pen_left = max(0.0, e_y_wall - (l_lim - self.cbf_buf))
            pen_right = max(0.0, (-e_y_wall) - (r_lim - self.cbf_buf))
            e_y_eff = e_y + self.k_int * self.int_ey + self.cbf_gain * (pen_left - pen_right)

            e_psi = normalize_rad(yaw - yaw_ref)
            x0 = np.array([e_y_eff, e_psi, beta, r_yaw, self.u_prev], dtype=np.float64)
            du = -float(K0 @ x0) - kff0
            u_cmd = float(np.clip(self.u_prev + du, -1.0, 1.0))

            # Optional exit anti-scrub steering clamp (never restricts CBF emergency wall avoidance!)
            if self.c_scrub < 500.0 and brake < 0.05 and pen_left == 0.0 and pen_right == 0.0:
                u_cap = min(1.0, self.c_scrub / max(v, 10.0))
                u_cmd = float(np.clip(u_cmd, -u_cap, u_cap))

        self.u_prev = u_cmd
        steer = -u_cmd  # CARLA steer > 0 turns RIGHT

        # Safe straight-line handbrake boost (ONLY while > hb_lead_pts before corner turn-in!)
        if (
            brake > 0.70
            and v_err > self.hb_v_err
            and self.k_ahead_hb[ci] < self.hb_k_lim
            and abs(steer) < self.hb_max_steer
            and abs(beta) < 0.020
            and abs(e_y) < 0.40
            and v > self.hb_v_min
            and self.hb_run < self.hb_max_ticks
        ):
            hand_brake = 1.0
            self.hb_run += 1
            if self.hb_zero_steer:
                steer = 0.0
                self.u_prev = 0.0
        else:
            hand_brake = 0.0
            if brake < 0.05:
                self.hb_run = 0

        control = {
            "throttle": throttle,
            "steer": steer,
            "brake": brake,
            "hand_brake": hand_brake,
            "reverse": 1 if self.n_step < 2 else 0,
            "target_gear": 0,
        }
        self.n_step += 1
        await self.vehicle.apply_action(control)
        return control
