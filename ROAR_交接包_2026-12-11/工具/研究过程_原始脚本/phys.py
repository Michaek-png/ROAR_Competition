"""Telemetry-calibrated point-mass lap model with cornering (slip-induced) drag.

dv/dt = a_eng(v) - D(|ay|)            (full throttle)
dv/dt = -(a_brk + D(|ay|))            (braking; a_brk limited)
ay = v^2 * kappa(s)
All functions are vectorised over a leading batch axis so many path variants can be
evaluated at once.
"""
import numpy as np

# engine: linear region then rev-limiter taper (from telemetry, |ay|<1)
ENG_A0 = 4.891
ENG_C = 0.04647
V_TAPER0 = 68.8
V_TOP = 71.62


def a_eng(v):
    a = ENG_A0 - ENG_C * v
    a_t0 = ENG_A0 - ENG_C * V_TAPER0
    taper = a_t0 * (V_TOP - v) / (V_TOP - V_TAPER0)
    return np.where(v > V_TAPER0, np.maximum(taper, 0.0), a)


class Drag:
    """D(ay) = k2*ay^2 + k4*ay^4 (+ optional k6*ay^6)."""

    def __init__(self, k2=0.0050, k4=8.4e-6, k6=0.0, scale=1.0):
        self.k2, self.k4, self.k6, self.scale = k2, k4, k6, scale

    def __call__(self, ay):
        a2 = ay * ay
        return self.scale * (self.k2 * a2 + self.k4 * a2 * a2 + self.k6 * a2 * a2 * a2)


def geometry_batch(P):
    """P: (B, M, 2) closed paths. Returns ds (B,M), kappa (B,M) Menger + 1-2-1 smoothing like the submission."""
    Pn = np.roll(P, -1, axis=1)
    Pp = np.roll(P, 1, axis=1)
    v1 = P - Pp
    v2 = Pn - P
    v3 = Pn - Pp
    d1 = np.linalg.norm(v1, axis=2)
    d2 = np.linalg.norm(v2, axis=2)
    d3 = np.linalg.norm(v3, axis=2)
    cross = v1[..., 0] * v2[..., 1] - v1[..., 1] * v2[..., 0]
    kappa = 2.0 * cross / np.maximum(d1 * d2 * d3, 1e-12)
    return d2, kappa


def lap_sim(ds, kappa, drag, ay_lim=27.0, a_brk=16.0, laps_fwd=2, v0=None, brake_circle=True, return_trace=False,
            v_cap_extra=None):
    """Quasi-steady lap sim for a batch of paths.

    ds, kappa: (B, M). Returns lap time (B,) of the converged flying lap (and traces if asked).
    Backward pass: max speed from which the car can still slow down (brake + scrub) to respect ay_lim.
    Forward pass: full throttle with cornering drag, clipped to the backward cap.
    """
    B, M = ds.shape
    k_abs = np.abs(kappa)
    v_lat = np.sqrt(ay_lim / np.maximum(k_abs, 1e-9))
    v_lat = np.minimum(v_lat, 200.0)
    if v_cap_extra is not None:
        v_lat = np.minimum(v_lat, v_cap_extra)
    cap = v_lat.copy()
    # backward: cap[i] <= sqrt(cap[i+1]^2 + 2*dec*ds[i])
    for _ in range(2):
        for i in range(M - 1, -1, -1):
            j = (i + 1) % M
            vn = cap[:, j]
            ay = np.minimum(vn * vn * k_abs[:, i], ay_lim)
            if brake_circle:
                ab = a_brk * np.sqrt(np.maximum(0.0, 1.0 - (ay / ay_lim) ** 2))
            else:
                ab = a_brk
            dec = ab + drag(ay) - a_eng(vn) * 0.0
            va = np.sqrt(vn * vn + 2.0 * dec * ds[:, i])
            cap[:, i] = np.minimum(cap[:, i], va)
    # forward
    if v0 is None:
        v = np.minimum(cap[:, 0], 60.0)
    else:
        v = np.minimum(cap[:, 0], v0)
    T = np.zeros(B)
    trace = np.zeros((B, M)) if return_trace else None
    for lap in range(laps_fwd):
        T[:] = 0.0
        for i in range(M):
            j = (i + 1) % M
            if return_trace:
                trace[:, i] = v
            ay = np.minimum(v * v * k_abs[:, i], 60.0)
            acc = a_eng(v) - drag(ay)
            v2 = v * v + 2.0 * acc * ds[:, i]
            vn = np.sqrt(np.maximum(v2, 1.0))
            vn = np.minimum(vn, cap[:, j])
            T += 2.0 * ds[:, i] / (v + vn)
            v = vn
    if return_trace:
        return T, trace, cap
    return T
