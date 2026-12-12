"""Telemetry harness: same race loop as competition_runner.evaluate_solution, plus per-tick logging.

Usage: python telemetry_run.py <competition_code_dir> <out_prefix> [laps]
Does not modify the competition repo; only imports it.
"""
import asyncio
import contextlib
import io
import json
import sys
import time

import numpy as np

CODE_DIR = sys.argv[1]
OUT = sys.argv[2]
LAPS = int(sys.argv[3]) if len(sys.argv) > 3 else 3
SUB_DIR = None
MODES = [m.split(",") for m in sys.argv[4].split(";")]  # per lap: "throttle,brake,hand_brake"
TEST_IDX = 2425
TEST_TICKS = 44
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
    location_sensor = vehicle.attach_location_in_world_sensor()
    velocity_sensor = vehicle.attach_velocimeter_sensor()
    rpy_sensor = vehicle.attach_roll_pitch_yaw_sensor()
    collision_sensor = vehicle.attach_collision_sensor(np.zeros(3), np.zeros(3))
    native = vehicle._base_actor

    phys = dump_physics(native)
    with open(OUT + "_physics.json", "w") as f:
        json.dump(phys, f, indent=1)
    print("physics dumped", flush=True)

    solution = RoarCompetitionSolution(
        waypoints,
        RoarCompetitionAgentWrapper(vehicle),
        None,
        location_sensor,
        velocity_sensor,
        rpy_sensor,
        None,
        collision_sensor,
    )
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
    test_state = {}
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
        ctrl = await solution.step()
        lap_no = len(lap_marks)
        if lap_no < len(MODES):
            if test_state.get(lap_no) is None and TEST_IDX <= int(solution.idx) < TEST_IDX + 60:
                test_state[lap_no] = 0
            if test_state.get(lap_no) is not None and test_state[lap_no] < TEST_TICKS:
                vals = [float(x) for x in MODES[lap_no]]
                th, br, hbk = vals[:3]
                ov = dict(ctrl)
                ov["throttle"], ov["brake"], ov["hand_brake"] = th, br, hbk
                if len(vals) > 3:
                    ov["reverse"] = int(vals[3])
                ov["steer"] = float(np.clip(ctrl["steer"], -0.02, 0.02))
                await vehicle.apply_action(ov)
                ctrl = ov
                test_state[lap_no] += 1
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
        tick += 1
        if tick % 1000 == 0:
            print(f"tick {tick} t={t:.1f}s v={np.hypot(vel[0], vel[1]):.1f} wp={rule.furthest_waypoints_index} wall={time.time()-t_wall0:.0f}s", flush=True)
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
    print(f"ELAPSED {elapsed:.2f} s  ticks={tick} lap_marks={lap_marks} collisions={collisions} wall={time.time()-t_wall0:.0f}s", flush=True)


asyncio.run(run())
