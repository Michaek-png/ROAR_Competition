"""Shared helpers: decode the embedded raceline of a submission.py, lateral offsets of one line relative to another."""
import base64, re, zlib
import numpy as np


def decode(path):
    src = open(path, encoding="utf-8").read()
    m = re.search(r"_MONZA_RACELINE_B64 = \((.*?)\n\)", src, re.S)
    raw = zlib.decompress(base64.b64decode("".join(re.findall(r'"([^"]*)"', m.group(1)))))
    M = int(np.frombuffer(raw[:4], dtype="<u4")[0]); p0 = np.frombuffer(raw[4:20], dtype="<f8"); off = 20
    dq = np.frombuffer(raw[off:off + (M - 1) * 4], dtype="<i2").reshape(-1, 2).astype(float); off += (M - 1) * 4
    l = np.frombuffer(raw[off:off + M * 2], dtype="<u2") / 100.0; off += M * 2
    rc = np.frombuffer(raw[off:off + M * 2], dtype="<u2") / 100.0
    r = np.vstack([p0, p0 + np.cumsum(dq, axis=0) / 2000.0])
    return r, l.astype(float), rc.astype(float)


def frame(r):
    seg = np.roll(r, -1, axis=0) - r
    ds = np.linalg.norm(seg, axis=1)
    tang = seg / ds[:, None]
    # central tangent (smoother normal) 
    tc = np.roll(r, -1, axis=0) - np.roll(r, 1, axis=0)
    tc = tc / np.linalg.norm(tc, axis=1)[:, None]
    ln = np.column_stack([-tc[:, 1], tc[:, 0]])
    return ds, tang, tc, ln


def curvature(r):
    a = np.roll(r, 1, axis=0); b = r; c = np.roll(r, -1, axis=0)
    ab = b - a; bc = c - b; ac = c - a
    cross = ab[:, 0] * bc[:, 1] - ab[:, 1] * bc[:, 0]
    return 2.0 * cross / (np.linalg.norm(ab, axis=1) * np.linalg.norm(bc, axis=1) * np.linalg.norm(ac, axis=1) + 1e-12)


def offsets(r0, ln0, tc0, rn):
    """Signed lateral offset (along ln0, left positive) at which the closed polyline rn crosses the normal through each r0[i]."""
    N = len(rn); e = np.zeros(len(r0)); j = int(np.argmin(np.linalg.norm(rn - r0[0], axis=1)))
    for i in range(len(r0)):
        best = None
        for dj in range(-40, 41):
            a = rn[(j + dj) % N]; b = rn[(j + dj + 1) % N]
            sa = float(np.dot(a - r0[i], tc0[i])); sb = float(np.dot(b - r0[i], tc0[i]))
            if sa <= 0.0 < sb or sa < 0.0 <= sb:
                t = -sa / (sb - sa); p = a + t * (b - a)
                val = float(np.dot(p - r0[i], ln0[i]))
                if best is None or abs(val) < abs(best[0]):
                    best = (val, (j + dj) % N)
        if best is None:
            k = int(np.argmin(np.linalg.norm(rn - r0[i], axis=1))); best = (float(np.dot(rn[k] - r0[i], ln0[i])), k)
        e[i] = best[0]; j = best[1]
    return e
