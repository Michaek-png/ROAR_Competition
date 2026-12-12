"""Offline: for every tested configuration, per-sector flying-lap time vs the lateral-acceleration cap used in that sector,
together with the smallest wall margin of that sector's corner. No simulator needed."""
import glob, os, re, subprocess, sys
import numpy as np

PY = sys.executable
SECT = [("S1", 400, 640), ("S2", 640, 820), ("S3", 820, 1290), ("S4", 1290, 1850), ("S5", 1850, 2620), ("S6", 2620, 2798)]

def parse_cfg(d):
    src = open(os.path.join(d, "submission.py"), encoding="utf-8").read()
    log = open(os.path.join(d, "build.log"), encoding="utf-8").read() if os.path.exists(os.path.join(d, "build.log")) else ""
    ay = float(re.search(r"self\.ay_max\s*=\s*([0-9.]+)", src).group(1))
    m = re.search(r"self\.corner_scales\s*=\s*(\[.*?\])\s*\n\s*(?:#|self\.)", src, re.S)
    scales = eval(m.group(1), {"__builtins__": {}}) if m else []
    look0 = float(re.search(r"self\.t_brake_look\s*=\s*([0-9.]+)", src).group(1))
    looks = []
    m = re.search(r"self\.look_scales\s*=\s*(\[.*?\])\s*\n", src)
    if m: looks = eval(m.group(1), {"__builtins__": {}})
    m = re.search(r"look table inserted: (\[.*?\])\s*\n", log)
    if m: looks = eval(m.group(1), {"__builtins__": {}})
    hb_off = []
    m = re.search(r"hb_off inserted: (\[.*?\])\s*\n", log)
    if m: hb_off = eval(m.group(1), {"__builtins__": {}})
    m = re.search(r"self\.hb_off\s*=\s*(\[.*?\])", src)
    if m: hb_off = eval(m.group(1), {"__builtins__": {}})
    no_hb = bool(re.search(r"self\.hb_v_err\s*=\s*999", src))
    line = "orig"
    if "raceline replaced" in log: line = "newline"
    m = re.search(r"self\.line_shifts\s*=\s*(\[.*?\])\s*\n", src)
    if m and eval(m.group(1), {"__builtins__": {}}): line = "shift"
    out = {}
    for name, i0, i1 in SECT:
        sc = 1.0
        for a, b, s in scales:
            if a <= i0 and i1 <= b: sc = s
        lk = look0
        for a, b, t in looks:
            if a <= i0 and i1 <= b: lk = t
        hb = "off" if (no_hb or any(a <= i0 and i1 <= b for a, b in hb_off)) else "on"
        out[name] = (ay * sc, lk, hb)
    return out, line

runs = []
for d in sorted(glob.glob("tests/*")):
    tel = os.path.join(d, "run_telemetry.npz")
    if os.path.exists(tel) and os.path.exists(os.path.join(d, "submission.py")):
        runs.append((os.path.basename(d), d, tel))
args = [PY, "-I", "sectors.py", "base.npz"] + ["%s=%s" % (n, t) for n, d, t in runs]
txt = ""
for n, d, t in runs:   # one run at a time: a broken telemetry file must not hide the others
    pr = subprocess.run([PY, "-I", "sectors.py", "base.npz", "%s=%s" % (n, t)], capture_output=True, text=True)
    if pr.returncode != 0:
        print("sectors.py failed for", n, "|", pr.stderr.strip().splitlines()[-1][:120] if pr.stderr.strip() else "")
    txt += pr.stdout
sect = {}
for ln in txt.splitlines():
    p = [x.strip() for x in ln.split("|")]
    if len(p) >= 7:
        head = p[0].split()
        if len(head) >= 3 and head[1] in ("L1", "L2", "L3"):
            try:
                vals = [float(x.split()[0]) if x.split() else float("nan") for x in p[1:7]]
            except ValueError:
                continue
            sect[(head[0], head[1])] = (head[2], vals, " ".join(head[3:]))
marg = {}
for n, d, t in runs:
    o = subprocess.run([PY, "-I", "passes.py", os.path.join(d, "submission.py"), t], capture_output=True, text=True).stdout
    for ln in o.splitlines():
        ln = ln.strip()
        if ln[:2] in ("L1", "L2", "L3"):
            cells = [c.strip() for c in ln[2:].split("|")]
            vals = []
            for c in cells:
                m = re.match(r"([+-][0-9.]+)@(\d+)\s+b(\d+)", c)
                vals.append((float(m.group(1)), int(m.group(3))) if m else None)
            marg[(n, ln[:2])] = vals
print("configs with a nominal run:", len(runs))
for k, (name, i0, i1) in enumerate(SECT):
    rows = []
    for n, d, t in runs:
        try:
            cfg, line = parse_cfg(d)
        except Exception as e:  # noqa: BLE001
            if k == 0: print("config parse failed for", n, "|", repr(e)[:120])
            continue
        if (n, "L2") not in sect:
            if k == 0: print("no L2 sector row for", n)
            continue
        tot, vals, crash = sect[(n, "L2")]
        v3 = sect.get((n, "L3"), (None, [float("nan")] * 6, ""))[1][k]
        ms = [marg.get((n, L), [None] * 6)[k] for L in ("L1", "L2", "L3")]
        ms = [x for x in ms if x]
        mm = min(x[0] for x in ms) if ms else float("nan"); bb = max(x[1] for x in ms) if ms else -1
        rows.append((cfg[name][0], cfg[name][1], cfg[name][2], line, vals[k], v3, mm, bb, n, tot))
    rows.sort()
    print("\n== %s (raceline %d-%d)   ay_cap  look  hb   line     L2 time  L3 time  min margin  max beta   config (3-lap total)" % (name, i0, i1))
    for r in rows:
        print("      %5.1f  %.2f  %-3s  %-7s  %7.3f  %7.3f   %+.3f      %3d      %s (%s)" % r)
