"""validate.py —— 对一份 submission.py 做全套验证（不带相机，每次三圈约 25 到 40 秒墙钟）。

用法：
    python validate.py <submission.py 所在目录> <仓库的 competition_code 目录> <输出目录> [quick]

    用带 carla 0.9.12 的 Python 运行；模拟器要已经开着（127.0.0.1:2000）；同一时间只跑一个。
    加 quick 只跑 4 次（约 3 分钟），用来确认环境和工具没问题；不加则跑全套 34 次（约 20 分钟）。

全套 34 次是什么：
     2 次正常运行
     8 次"刹车指令晚一拍"：晚踩 4 次、晚松 4 次；每次在 3 圈 x 6 个弯各注入一处（18 处）
     4 次"手刹指令晚一拍"：晚放 2 次、晚上 2 次；每次在 3 圈 x 1 号弯和 4 号弯各注入一处（6 处）
    20 次单拍油门微扰动：第 N 拍把油门乘以一个系数，其中 10 次落在第 1 圈末段
    注入类运行里有一部分还叠加了一次微扰动，为的是让之后每个弯落在不同的相位上。

判定：任何一次运行出现碰撞（冲量 > 100，官方流程里会被送回起点）就是不通过；该次运行在碰撞处停止。
每次运行的日志（.log）和遥测（_telemetry.npz）写在输出目录里；最后打印汇总和各弯最小离墙余量。
实际干活的是同目录下的 fast_run.py，本脚本只是按固定的清单逐个调用它。
"""
import os
import re
import subprocess
import sys
import time

# 单拍油门微扰动：(第几拍, 油门乘以多少)。1900-2050 拍是第 1 圈末段。
PERTURB = [(100, 0.0), (150, 0.7), (200, 0.5), (250, 0.0), (300, 0.5), (400, 0.8), (700, 0.0), (1000, 0.0),
           (1300, 0.0), (1600, 0.0), (1900, 0.0), (1915, 0.0), (1930, 0.0), (1945, 0.5), (1960, 0.0),
           (1975, 0.0), (1990, 0.0), (2005, 0.5), (2020, 0.0), (2050, 0.0)]
# 注入类运行叠加的微扰动（-1 表示不叠加），用来换相位
PHASES = [(-1, 1.0), (150, 0.0), (200, 0.5), (300, 0.5)]
QUICK = ("run1", "inj_ON1", "inj_HF1", "p1900_0.0")


def all_corners(kind):
    return ",".join("%d:C%d:%s" % (lap, c, kind) for lap in (1, 2, 3) for c in (1, 2, 3, 4, 5, 6))


def handbrake_corners(kind):
    # 手刹只在 1 号弯和 4 号弯前使用
    return ",".join("%d:%s:%s" % (lap, c, kind) for c in ("C1", "C4") for lap in (1, 2, 3))


def plan(quick):
    runs = [("run1", "", -1, 1.0), ("run2", "", -1, 1.0)]
    for i, (ct, cv) in enumerate(PHASES, 1):
        runs.append(("inj_ON%d" % i, all_corners("onset"), ct, cv))       # 刹车晚踩
    for i, (ct, cv) in enumerate(PHASES, 1):
        runs.append(("inj_TR%d" % i, all_corners("thron"), ct, cv))       # 刹车晚松
    for i, (ct, cv) in enumerate(PHASES[:2], 1):
        runs.append(("inj_HF%d" % i, handbrake_corners("hboff"), ct, cv))  # 手刹晚放
    for i, (ct, cv) in enumerate(PHASES[:2], 1):
        runs.append(("inj_HN%d" % i, handbrake_corners("hbon"), ct, cv))   # 手刹晚上
    for ct, cv in PERTURB:
        runs.append(("p%d_%s" % (ct, cv), "", ct, cv))
    if quick:
        runs = [r for r in runs if r[0] in QUICK]
    return runs


def run_one(py, runner, repo, sub_dir, out_dir, tag, spec, ct, cv):
    env = dict(os.environ)
    for k in ("WITH_CAM", "MAX_TICKS"):
        env.pop(k, None)
    env.update({"HOLD_SPEC": spec, "CUT_TICK": str(ct), "CUT_VAL": str(cv), "STOP_ON_CRASH": "1",
                "PYTHONIOENCODING": "utf-8"})
    log_path = os.path.join(out_dir, tag + ".log")
    t0 = time.time()
    with open(log_path, "wb") as log:
        subprocess.call([py, runner, repo, os.path.join(out_dir, tag), "3", sub_dir],
                        stdout=log, stderr=subprocess.STDOUT, env=env)
    with open(log_path, encoding="utf-8", errors="replace") as f:
        text = f.read()
    m = re.search(r"^ELAPSED\s+([0-9.]+|nan)\s+s", text, re.M)
    late = re.search(r"LATE_MSGS n=(\d+) of (\d+)", text)
    res = {
        "tag": tag,
        "fired": len(re.findall(r"^HOLD fired", text, re.M)),
        "late": int(late.group(1)) if late else -1,
        "wall": time.time() - t0,
        "elapsed": None,
        "tail": [x for x in text.strip().splitlines()[-3:]],
    }
    if "MAJOR COLLISION" in text:
        res["status"] = "CRASH"
    elif m and m.group(1) != "nan":
        res["status"] = "OK"
        res["elapsed"] = float(m.group(1))
    else:
        res["status"] = "ERROR"
    return res


def main():
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass
    if len(sys.argv) < 4:
        print(__doc__)
        return 2
    sub_dir = os.path.abspath(sys.argv[1])
    repo = os.path.abspath(sys.argv[2])
    out_dir = os.path.abspath(sys.argv[3])
    quick = len(sys.argv) > 4 and sys.argv[4] == "quick"
    here = os.path.dirname(os.path.abspath(__file__))
    runner = os.path.join(here, "fast_run.py")
    for need in (os.path.join(sub_dir, "submission.py"), os.path.join(repo, "competition_runner.py"), runner):
        if not os.path.isfile(need):
            print("找不到文件：" + need)
            return 2
    os.makedirs(out_dir, exist_ok=True)
    runs = plan(quick)
    print("被测文件：" + os.path.join(sub_dir, "submission.py"))
    print("共 %d 次三圈运行，日志写到：%s" % (len(runs), out_dir), flush=True)
    results = []
    for n, (tag, spec, ct, cv) in enumerate(runs, 1):
        r = run_one(sys.executable, runner, repo, sub_dir, out_dir, tag, spec, ct, cv)
        results.append(r)
        el = "%.2f s" % r["elapsed"] if r["elapsed"] is not None else "  --    "
        print("[%2d/%d] %-10s %-5s %s  注入 %2d 处  指令晚到 %2d 拍  (墙钟 %.0f 秒)"
              % (n, len(runs), tag, r["status"], el, r["fired"], r["late"], r["wall"]), flush=True)
        if r["status"] != "OK":
            for line in r["tail"]:
                print("        | " + line[:200])
        if r["status"] == "ERROR" and n == 1:
            print("第一次运行就没跑完，多半是模拟器没开、端口不对，或出生点上留着上一次的车。先解决这个再重跑。")
            return 2
    ok = [r for r in results if r["status"] == "OK"]
    crash = [r for r in results if r["status"] == "CRASH"]
    err = [r for r in results if r["status"] == "ERROR"]
    print("")
    print("汇总：%d 次运行，完成 %d，碰撞 %d，出错 %d；共注入 %d 处指令晚一拍"
          % (len(results), len(ok), len(crash), len(err), sum(r["fired"] for r in results)))
    if ok:
        print("完成的运行成绩：%.2f - %.2f s" % (min(r["elapsed"] for r in ok), max(r["elapsed"] for r in ok)))
    if crash:
        print("碰撞的运行：" + ", ".join(r["tag"] for r in crash))
    if err:
        print("出错的运行（不是碰撞，看对应的 .log）：" + ", ".join(r["tag"] for r in err))
    verdict = "PASS（全部完成，零碰撞）" if len(ok) == len(results) else "FAIL"
    print("结论：" + verdict)
    print("")
    print("各弯最小离墙余量（米；margin.py 的输出，C1-C6 是六个刹车弯，passes 是通过次数）：", flush=True)
    subprocess.call([sys.executable, os.path.join(here, "margin.py"), os.path.join(sub_dir, "submission.py"),
                     os.path.join(out_dir, "*_telemetry.npz")])
    return 0 if len(ok) == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
