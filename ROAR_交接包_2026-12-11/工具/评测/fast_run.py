"""fast_run.py —— 不带相机的快速三圈测试。
比赛循环与仓库里 competition_runner.evaluate_solution 的写法相同，只是默认不挂相机和占据图传感器，并逐拍记录遥测。
三圈约 25 到 40 秒墙钟，成绩与官方流程相差不超过 0.1 秒（2026-12-10/11 实测）。

用法：
    python fast_run.py <仓库的 competition_code 目录> <输出前缀> [圈数，默认 3] [submission.py 所在目录]

    给出第 4 个参数时，用那个目录里的 submission.py 代替仓库里的；runner 和 infrastructure 仍然用仓库的。
    要求模拟器已经开着（127.0.0.1:2000），用带 carla 0.9.12 的 Python 运行，同一时间只跑一个。

输出：
    <输出前缀>_telemetry.npz   逐拍数据（位置、速度、姿态、控制量、参考线点号、碰撞冲量等）
    <输出前缀>_physics.json    车辆物理参数
    标准输出里的结果行：
        ELAPSED 313.65 s ...            三圈成绩（STOP_ON_CRASH=1 且撞了时为 nan）
        MAJOR COLLISION t=... impulse=  碰撞（冲量 > 100，官方流程里会被送回起点）
        LATE_MSGS n=...                 有多少拍的控制指令晚一拍才生效
        HOLD fired ...                  一次人为注入的"指令晚一拍"

环境变量（都可以不设）：
    STOP_ON_CRASH=1         碰撞后立刻停止；不设则像官方流程一样送回起点继续
    CUT_TICK=N CUT_VAL=x    第 N 拍把油门乘以 x（单拍微扰动，用来改变之后每个弯的相位）
    HOLD_SPEC=圈:弯:类型,…   在指定圈的指定弯强制"指令晚一拍"。弯写 C1..C6；类型：
                            onset 刹车晚踩一拍 / thron 刹车晚松一拍 / hbon 手刹晚上一拍 / hboff 手刹晚放一拍
    WITH_CAM=1              挂上与官方流程相同的相机和占据图传感器（慢；同一个模拟器进程里跑多了会崩）
    MAX_TICKS=N             只跑 N 拍（做起步试验用）

本脚本只导入仓库代码，不修改仓库。为了记录诊断数据，它直接读取了 CARLA 原生车辆对象；这只是测试工具的做法，
参赛的 submission.py 里没有这样做，比赛规则也不允许参赛代码这样做。
"""
import asyncio
import contextlib
import io
import json
import sys
import time

import os

import numpy as np

CUT_TICK = int(os.environ.get("CUT_TICK", "-1"))
CUT_VAL = float(os.environ.get("CUT_VAL", "1.0"))
STOP_ON_CRASH = os.environ.get("STOP_ON_CRASH", "0") == "1"
MAX_TICKS = int(os.environ.get("MAX_TICKS", "0"))
WITH_CAM = os.environ.get("WITH_CAM", "0") == "1"
# Fault injection: "the command of this tick reaches the car one tick late" (the previous control stays for one tick).
# HOLD_SPEC = "lap:corner:kind,..." with kind in onset (throttle 1->0), hbon, hboff, thron (throttle 0->1)
HOLD_SPEC = [x for x in os.environ.get("HOLD_SPEC", "").split(",") if x]
CORNER_WIN = {"C1": (430, 540), "C2": (660, 770), "C3": (840, 980), "C4": (1320, 1440), "C5": (1880, 2010), "C6": (2650, 2760)}


class HoldWrapper:
    """Passes everything through to the real agent wrapper, except that at the selected transitions the new command is dropped
    for one tick and the previous one is re-applied (what a one-tick-late control message does)."""

    def __init__(self, inner):
        self._inner = inner
        self._last = None
        self.lap = 1
        self.solution = None
        self.pending = [tuple(x.split(":")) for x in HOLD_SPEC]
        self.fired = []
        self.tick = 0

    def __getattr__(self, name):
        return getattr(self._inner, name)

    async def apply_action(self, action):
        last = self._last
        if last is not None and self.pending and self.solution is not None:
            ci = int(self.solution.idx)
            for spec in list(self.pending):
                lap, corner, kind = spec
                lo, hi = CORNER_WIN[corner]
                if int(lap) != self.lap or not (lo <= ci <= hi):
                    continue
                th0, th1 = float(last["throttle"]), float(action["throttle"])
                hb0, hb1 = float(last["hand_brake"]), float(action["hand_brake"])
                hit = ((kind == "onset" and th0 == 1.0 and th1 == 0.0) or (kind == "hbon" and hb0 == 0.0 and hb1 == 1.0)
                       or (kind == "hboff" and hb0 == 1.0 and hb1 == 0.0) or (kind == "thron" and th0 == 0.0 and th1 == 1.0))
                if hit:
                    self.pending.remove(spec)
                    self.fired.append((spec, self.tick, ci))
                    print("HOLD fired %s at tick %d ci %d" % (":".join(spec), self.tick, ci), flush=True)
                    return await self._inner.apply_action(last)
        self._last = dict(action)
        return await self._inner.apply_action(action)
CODE_DIR = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(os.path.dirname(os.path.abspath(OUT)), exist_ok=True)  # 输出文件夹不存在就先建好
LAPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
SUB_DIR = sys.argv[4] if len(sys.argv) > 4 else None
sys.path.insert(0, CODE_DIR)
if SUB_DIR:
    sys.path.insert(0, SUB_DIR)  # test submission.py shadows the repo one; runner/infrastructure still come from the repo

import carla  # noqa: E402
import roar_py_carla  # noqa: E402
import roar_py_interface  # noqa: E402
from infrastructure import RoarCompetitionAgentWrapper  # noqa: E402
from competition_runner import RoarCompetitionRule  # noqa: E402
from submission import RoarCompetitionSolution  # noqa: E402
import submission as _sub  # noqa: E402
print("submission from:", _sub.__file__, flush=True)


def dump_physics(native):
    pc = native.get_physics_control()
    d = dict(
        torque_curve=[(p.x, p.y) for p in pc.torque_curve],
        max_rpm=pc.max_rpm,
        moi=pc.moi,
        damping_rate_full_throttle=pc.damping_rate_full_throttle,
        damping_rate_zero_throttle_clutch_engaged=pc.damping_rate_zero_throttle_clutch_engaged,
        damping_rate_zero_throttle_clutch_disengaged=pc.damping_rate_zero_throttle_clutch_disengaged,
        use_gear_autobox=pc.use_gear_autobox,
        gear_switch_time=pc.gear_switch_time,
        clutch_strength=pc.clutch_strength,
        final_ratio=pc.final_ratio,
        forward_gears=[dict(ratio=g.ratio, down_ratio=g.down_ratio, up_ratio=g.up_ratio) for g in pc.forward_gears],
        mass=pc.mass,
        drag_coefficient=pc.drag_coefficient,
        center_of_mass=(pc.center_of_mass.x, pc.center_of_mass.y, pc.center_of_mass.z),
        steering_curve=[(p.x, p.y) for p in pc.steering_curve],
        use_sweep_wheel_collision=pc.use_sweep_wheel_collision,
        wheels=[
            dict(
                tire_friction=w.tire_friction,
                damping_rate=w.damping_rate,
                max_steer_angle=w.max_steer_angle,
                radius=w.radius,
                max_brake_torque=w.max_brake_torque,
                max_handbrake_torque=w.max_handbrake_torque,
                position=(w.position.x, w.position.y, w.position.z),
                long_stiff_value=getattr(w, "long_stiff_value", None),
                lat_stiff_max_load=getattr(w, "lat_stiff_max_load", None),
                lat_stiff_value=getattr(w, "lat_stiff_value", None),
            )
            for w in pc.wheels
        ],
    )
    bb = native.bounding_box
    d["bbox_extent"] = (bb.extent.x, bb.extent.y, bb.extent.z)
    return d


async def run():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(20.0)
    inst = roar_py_carla.RoarPyCarlaInstance(client)
    world = inst.world
    world.set_control_steps(0.05, 0.005)
    world.set_asynchronous(False)
    print("map:", world.map_name, flush=True)

    waypoints = world.maneuverable_waypoints
    vehicle = world.spawn_vehicle(
        "vehicle.tesla.model3",
        waypoints[0].location + np.array([0, 0, 1]),
        waypoints[0].roll_pitch_yaw,
        True,
    )
    assert vehicle is not None, "spawn failed (leftover actor at spawn?)"
    camera = occupancy = None
    if WITH_CAM:   # same sensor set, in the same order, as competition_runner.evaluate_solution
        camera = vehicle.attach_camera_sensor(
            roar_py_interface.RoarPyCameraSensorDataRGB,
            np.array([-2.0 * vehicle.bounding_box.extent[0], 0.0, 3.0 * vehicle.bounding_box.extent[2]]),
            np.array([0, 10 / 180.0 * np.pi, 0]), image_width=1024, image_height=768)
    location_sensor = vehicle.attach_location_in_world_sensor()
    velocity_sensor = vehicle.attach_velocimeter_sensor()
    rpy_sensor = vehicle.attach_roll_pitch_yaw_sensor()
    if WITH_CAM:
        occupancy = vehicle.attach_occupancy_map_sensor(50, 50, 2.0, 2.0)
    collision_sensor = vehicle.attach_collision_sensor(np.zeros(3), np.zeros(3))
    native = vehicle._base_actor

    phys = dump_physics(native)
    with open(OUT + "_physics.json", "w") as f:
        json.dump(phys, f, indent=1)
    print("physics dumped", flush=True)

    agent = HoldWrapper(RoarCompetitionAgentWrapper(vehicle)) if HOLD_SPEC else RoarCompetitionAgentWrapper(vehicle)
    if not HOLD_SPEC:
        agent._last = None
    solution = RoarCompetitionSolution(
        waypoints,
        agent,
        camera,
        location_sensor,
        velocity_sensor,
        rpy_sensor,
        occupancy,
        collision_sensor,
    )
    if HOLD_SPEC:
        agent.solution = solution
    rule = RoarCompetitionRule(waypoints * LAPS, vehicle, world)
    for _ in range(20):
        await world.step()
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink):
        rule.initialize_race()

    start_time = world.last_tick_elapsed_seconds
    await vehicle.receive_observation()
    await solution.initialize()

    rows = []
    late_msgs = []
    crashed = False
    n_wp = len(waypoints)
    lap_marks = []
    next_lap = n_wp
    collisions = []
    t_wall0 = time.time()
    tick = 0
    while True:
        t = world.last_tick_elapsed_seconds - start_time
        await vehicle.receive_observation()
        with contextlib.redirect_stdout(sink):
            await rule.tick()
        sink.seek(0)
        sink.truncate(0)
        imp = float(np.linalg.norm(collision_sensor.get_last_observation().impulse_normal))
        if imp > 100.0:
            collisions.append((t, imp))
            print(f"MAJOR COLLISION t={t:.2f} impulse={imp:.1f}", flush=True)
            crashed = True
            if STOP_ON_CRASH:
                break
            await rule.respawn()
        if rule.furthest_waypoints_index >= next_lap:
            lap_marks.append(t)
            next_lap += n_wp
            print(f"lap mark {len(lap_marks)} at t={t:.2f}", flush=True)
        if rule.lap_finished():
            break

        loc = np.asarray(location_sensor.get_last_gym_observation(), dtype=np.float64)
        vel = np.asarray(velocity_sensor.get_last_gym_observation(), dtype=np.float64)
        rpy = np.asarray(rpy_sensor.get_last_gym_observation(), dtype=np.float64)
        if HOLD_SPEC:
            agent.lap = len(lap_marks) + 1
            agent.tick = tick
        ctrl = await solution.step()
        if tick == CUT_TICK:
            ov = dict(ctrl)
            ov["throttle"] = float(ctrl["throttle"]) * CUT_VAL
            await vehicle.apply_action(ov)
            ctrl = ov
        nc = native.get_control()
        acc = native.get_acceleration()
        av = native.get_angular_velocity()
        ci = int(solution.idx)
        rows.append((
            t, loc[0], loc[1], loc[2], vel[0], vel[1], vel[2], rpy[0], rpy[1], rpy[2],
            float(ctrl["throttle"]), float(ctrl["steer"]), float(ctrl["brake"]), float(ctrl["hand_brake"]),
            ci, float(solution.v_target[ci]), int(nc.gear), acc.x, acc.y, acc.z, av.z,
            rule.furthest_waypoints_index, imp,
        ))
        await world.step()
        # did the simulator really use this tick's command? (the snapshot reports the control the car had during the tick)
        sent = agent._last if (HOLD_SPEC and agent._last is not None) else ctrl
        nc2 = native.get_control()
        if (abs(nc2.throttle - float(sent["throttle"])) > 1e-3 or abs(nc2.brake - float(sent["brake"])) > 1e-3
                or abs(nc2.steer - float(sent["steer"])) > 1e-4 or bool(nc2.hand_brake) != bool(sent["hand_brake"])):
            late_msgs.append((tick, int(solution.idx), float(sent["throttle"]), float(nc2.throttle), float(sent["brake"]), float(nc2.brake)))
        tick += 1
        if tick % 1000 == 0:
            print(f"tick {tick} t={t:.1f}s v={np.hypot(vel[0], vel[1]):.1f} wp={rule.furthest_waypoints_index} wall={time.time()-t_wall0:.0f}s", flush=True)
        if MAX_TICKS > 0 and tick >= MAX_TICKS:
            g = [int(r[16]) for r in rows[:8]]
            vv = float(np.hypot(rows[-1][4], rows[-1][5]))
            print("SHORT gear8=%s v_end=%.2f" % ("".join("R" if x < 0 else str(x) for x in g), vv), flush=True)
            vehicle.close()
            return
        if t > 600.0:
            print("timeout", flush=True)
            break

    elapsed = world.last_tick_elapsed_seconds - start_time
    vehicle.close()
    cols = ["t", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "throttle", "steer", "brake", "hand_brake",
            "ci", "v_target", "gear", "ax", "ay", "az", "wz", "wp_idx", "impulse"]
    arr = np.array(rows, dtype=np.float64)
    np.savez(OUT + "_telemetry.npz", data=arr, cols=np.array(cols), lap_marks=np.array(lap_marks),
             elapsed=elapsed, wp=np.array([w.location for w in waypoints]),
             wp_width=np.array([w.lane_width for w in waypoints]))
    if crashed and STOP_ON_CRASH:
        elapsed = float("nan")
    print("LATE_MSGS n=%d of %d ticks: %s" % (len(late_msgs), tick, [(k, c, "th %.0f->%.0f" % (b_, a_) if a_ != b_ else "br %.2f->%.2f" % (d_, e_)) for k, c, a_, b_, d_, e_ in late_msgs][:10]), flush=True)
    print(f"ELAPSED {elapsed:.2f} s  ticks={tick} lap_marks={lap_marks} collisions={collisions} wall={time.time()-t_wall0:.0f}s", flush=True)


asyncio.run(run())
