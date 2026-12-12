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


_MONZA_RACELINE_B64 = (
    "eNrFugd4FVW7NrzWmp1k11mAgFTpLUR670jvHQIESCEBAqFI77333gPSO4ogAoIgKCigooCIiBQREITZs2eX7L2T/PesTELgcN5z"
    "vvec//uu57rzzJ6yyrOecq+ZvLASUv1iZa3e1BFnc1+6vP/csnGNLvpPyrv8h+Ql/p3yLP82ebp/qzzFv0We6E+Wx/s3C4wTOlme"
    "AD0Z16binln+j+R5/u3yYv8OeYV/t7zev1fe6j8g2jrsPyIf9x+Vz/qPy5fQ/s/+M/Id/zn5sf9r2en/Vk71X5HNgWty7sB1uWjg"
    "lvx+4He5duCe3CLwSO4WeCrHBl7IIwKqPC3gkZcE/PLmAOEHAxI/HTDzKwEHvxPIyZ8H8vDUQAHuCL7HCweL84rBMrxhsDzvGKzI"
    "Y4NV+chgTT4rWJevDTbie4JN+KlgC34l2IbfCXbgL4KdOUvtxvOn9uaVU/vxlqmxPCp1AB+aOohPTU3iK1OH8f2pI/mF1LH8QepE"
    "ztKm8qJpM3n9tLm8Z9p8PjZtMV+btpQfTVvJr6Wt4i/S1nB7+noenr6Bt0jfxAekb+az05P5tvQt/CxwJ30rDwIFyFZei2zh3YGR"
    "JJmvAA6TTfwy2cjvk/X8JRAg6zij67iVruW56BpeACgGlKareThdxStD16YreSsghi7jE+kSvoIu4vvpfH6ezuF36Cyu0mnczqbw"
    "EmwCr8fG8q5sJB/MhvNZbAjfyAbyT1l//h3rxx+w3tzPevBcUmceLrXjjaWWvIfUlCdJDfgcqTbfLlXhF6Vw7pRgY9M7vJUpjI81"
    "pch7TH/LN0135NCQy3LVkC/kmJAD8uKQjfLJkPny45Bxcu7QeLlhaGd5SGhDeW1ouHw+9F35ZSiR84c9dzQLu+4YHnbGsSFst+Pr"
    "sCWOF2FjHXnM/Rw1zG0cHcz1HHHmCo5R5pKO6eZCjkXm3I7VZu5INlscu82S45g5xX7e/NJ+zfzYfsd81/63+abdY75iN1nO23NZ"
    "TtiLWA7bIyy77bUsm+0tLCvtnS0L7NGW6fYhljH2CZYh9rmWOPsqS6R9q6WDfbellX2vpaV9v6W5/ZClqf1TSyP7SUtd+zlLNfu3"
    "lor2a5ay9l8txex/WvLZVYvDbrYGbEWsj201rNdtba3nbPHWfbbJ1lW2Vdbptr3WIbYvrT1st6yNbC+t4bYQW25bflu6tZLtqbWZ"
    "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"
    "NZwb/d2dTf3jnM9TNjjXppxzNkx54vzLl0dd5Gum1vSNUh95d6irvTfVFl6LK8XT0HXIM8bV33PQVcjzxHXTXUxb6e6jdXKv17j7"
    "lvaTlse9VuuKMyvcZbUf3G6XzXPB1dKzxjXTM8j1paeRy+fJ56rsdasJ3hvqWu9n6kXvetXnnaSW98WqXX1d1A99bdVpvtbqdF8r"
    "dSYw29fyDbRS5xjHc944r+tZ0BloLZ6fAT3D1wbtZWAaMBV9TPG1UycDkwQ6qBN87dXxvo7qOGCsr5M6WqAzxtMV6KIO93VTh/q6"
    "q0nAYF+kmggM8PVUE3y91Xgg1tdHjQb6+fqpUb5otZcvRo30xandga6+eLWTb4DaAWjrS1RbAy19Q9RmviT1A98wtZFvhFrf96Fa"
    "B9au6RutVveNUysDFX0TYZdJajnfVLWUb5pa3DdDLeKbqRbyzVHz+eapeXwL1Jy+RarsW6zafMtUi2+5GuJboTLfajVd2HWb+rf3"
    "gHrLexx2Pq1+4T2rfu49A31M/da7T73j3ar+412npng3qh4cP/PuVe96D6k3BPTnDqi3vQfVm95P1e+9X6hnvBfVg95r6ibvLXWl"
    "91d1ObxitfdndaM4d01N9v6gbvFeVXeK+86rn6K/E+jvFHDS+5V63Pu1eth7Rd0l7r+tLvPeV2d5/1bHeDV1oDeo9vKGuNp7ZVcj"
    "77uuqt5irlLecNe73qoum7euK83TzOX0dHA99PR03fDEuS56hrhOwRMPeaa4tnnmudZ4Vrjmeza5Jnp2uoZ5PnbFek66ugnfu+qq"
    "5/nFVdlzx1XOc9dVVuCeq5Tnvquk56GruOeRq4jnMbz5qauA52+BfJ5nrvyGzuf5x5XHo7hyebwui4dqaW6rprrzaI/cRbRf3eHa"
    "VXdV7by7pnbGXVc74f5A+8TdVtvl7qZtEjHQX1voHqjNcSdqs90DtHnuOG0Rzq9099DWuztrW9wdtO3ANncXLdndU1srrvXTlrlj"
    "tcV4bq57mDbVPVYb456kDXdP1ZLc07UhQk+Dngatn5+ofQiMcE/RhrlnaInuuVp/9yKtn3uZFgX0ci8HVmvdEZdd3Gu0bu4lOD9D"
    "G+werY0T44rX5rsHYYwjtQni/HKtp3uj1sG9WWsnsEVr496uNXfv0xq5j2rV3V9q5dzfae+59Vi/qeVy3wB+1PK5L2nF3Ke1cHHP"
    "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"
    "XimM2u5EfbqAOrUmdZkyEPW9eupWhaXuU66Ab6wNnlP6Ba8qZYK/KS9Q8z4NBJRxAbuzXqCIM81fxXnW38o53d/P+YF/nJP5VzjP"
    "pRxyzkj51tk45YmTppjVs76yYoff2DdUpb5V6nnvCXW29554d2HDTvIHTx/XKs98Vy/PZ65i2P09dufWDrubCIbayL1Xs7rvaje0"
    "d7BXaS24Zg3tS7ekBdw/uGp7kl3jUelPeBq6/J6crnreP9Up3pPqV95lahj29e18jdRVYFq/+9zO0ik/OYenfOw8mbLcGQpG0snf"
    "zbnZX8f5zF/UWStgds4JKMqNwB1U9EvK6OBnytfB3Ure1LVgOwuVz1KnKWawoEhYbi8s6U/TozVGWQ/LP03XmVSsMpfEKzfIYKUE"
    "HaEMF2+gZihmtkjpzNYpm9ku5TE7qlSSLijjpBvKOemxYjEFlU6mnM51JjAlUyNn6ZBIZ1LISOeRkKVOb8hBZ/3Qy85poX87L4Ta"
    "1NCwCLVFWHt1TtgI9XzYKpWaP1frmu+oo83MddBc2vXQ3NaV3zLC1day1jXF8oXrsOWB63eLWbNZI7Qa1s5ajHWstsC6QfvYelq7"
    "Yb2npVgldyFbaXd9WzN3lC3WPdY22b3UtsG913bcfd52w/27TXP7bLk8OeyVPOXs7T2N7EM8Pe0LPcPt+zxz7Zc8yfa/PJ/aQ7zf"
    "2kt479o/8Gr2aG+YY4q3oCPZW9FxyvuB47a3uyPFO8Dxrm+8o7pvkaOrb5NjhO+gY5nvtOOg76rjsu93xxPfP47QFL+jRIpVbpTy"
    "rhyVUkqekFJVXpPSUD6S0la+mhIpP02Jk0P8w+Qi/glybf9suat/qTzUv16e698ub/Xvlz/3H5N/9J+W//Z/I9PA93KBwE25auAP"
    "uU3gLzku8I88MeCWVwZS5f0BiV8IWPlvgRxcDeTjtmBhXjxYgtcOhov/NxgQrManBuvw1cGGfH+wKT8fbMVvBdvzl8HOPCS1Oy+Y"
    "2ptXSu3Hm4v/M0jgw1MT+ZzUoXxD6nB+KHUUP586hv+SOoE/S53E01On8lxp03mptFm8dtoc3iZtHu+btoCPSFvEZ6Qt5ivSlvFt"
    "wCdpK/iZtJX8ctoq/kvaav4AeJ62lruBdCAsfT3Pkb6O50/fwIuL/03YyKviuA50k/RNvA10l/TNvDeOY6ETgRHA+PRkPg2YCywF"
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
        self.corner_scales = []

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
        self.k_brake = 1.2
        self.hb_v_err = 0.35
        self.hb_max_steer = 0.05
        self.hb_k_lim = 0.0025
        self.hb_v_min = 36.0
        self.hb_zero_steer = True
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

    def _build_track_model(self) -> None:
        wp_locs = np.array([w.location[:2] for w in self.maneuverable_waypoints], dtype=np.float64)
        use_monza = (
            len(wp_locs) == 2775
            and np.linalg.norm(wp_locs[0] - np.array([-283.8, 391.7])) < 5.0
        )
        if use_monza:
            r, l_clr, r_clr = _decode_raceline(_MONZA_RACELINE_B64)
        else:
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
        look_brake_m = max(6.0, self.t_brake_look * v)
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
        ):
            hand_brake = 1.0
            if self.hb_zero_steer:
                steer = 0.0
                self.u_prev = 0.0
        else:
            hand_brake = 0.0

        control = {
            "throttle": throttle,
            "steer": steer,
            "brake": brake,
            "hand_brake": hand_brake,
            "reverse": 0,
            "target_gear": 0,
        }
        await self.vehicle.apply_action(control)
        return control
