"""Launch experiment: spawn like the runner, 20 pre-roll ticks, then a scripted control sequence. Usage: launch_test.py <code_dir> <seq>
seq = name of a built-in sequence."""
import asyncio, sys
import numpy as np
sys.path.insert(0, sys.argv[1])
import carla, roar_py_carla, roar_py_interface  # noqa
from infrastructure import RoarCompetitionAgentWrapper  # noqa

SEQ = sys.argv[2]
NT = 110
QUIET = len(sys.argv) > 3

def ctrl(th=1.0, br=0.0, hb=0.0, rev=0):
    return {"throttle": th, "steer": 0.0, "brake": br, "hand_brake": hb, "reverse": rev, "target_gear": 0}

def seq_control(k):
    if SEQ == "A":
        return ctrl()
    if SEQ == "B":   # one tick of reverse (no throttle), then forward
        return ctrl(th=0.0, rev=1) if k == 0 else ctrl()
    if SEQ == "C":   # one tick reverse with throttle
        return ctrl(th=1.0, rev=1) if k == 0 else ctrl()
    if SEQ == "D":   # two ticks reverse, no throttle
        return ctrl(th=0.0, rev=1) if k < 2 else ctrl()
    if SEQ == "E":   # one tick reverse with brake held
        return ctrl(th=0.0, br=1.0, rev=1) if k == 0 else ctrl()
    if SEQ == "F":   # one tick reverse + throttle + brake
        return ctrl(th=1.0, br=1.0, rev=1) if k == 0 else ctrl()
    if SEQ == "C2":  # two ticks reverse with throttle
        return ctrl(th=1.0, rev=1) if k < 2 else ctrl()
    if SEQ == "C3":  # three ticks reverse with throttle
        return ctrl(th=1.0, rev=1) if k < 3 else ctrl()
    raise SystemExit("bad seq")

async def run():
    client = carla.Client("127.0.0.1", 2000); client.set_timeout(20.0)
    inst = roar_py_carla.RoarPyCarlaInstance(client); world = inst.world
    world.set_control_steps(0.05, 0.005); world.set_asynchronous(False)
    wps = world.maneuverable_waypoints
    vehicle = world.spawn_vehicle("vehicle.tesla.model3", wps[0].location + np.array([0, 0, 1]), wps[0].roll_pitch_yaw, True)
    assert vehicle is not None
    loc_s = vehicle.attach_location_in_world_sensor(); vel_s = vehicle.attach_velocimeter_sensor(); rpy_s = vehicle.attach_roll_pitch_yaw_sensor()
    native = vehicle._base_actor
    wrapped = RoarCompetitionAgentWrapper(vehicle)
    for _ in range(20):
        await world.step()
    await vehicle.receive_observation()
    p0 = np.asarray(loc_s.get_last_gym_observation(), dtype=float)
    yaw0 = float(np.asarray(rpy_s.get_last_gym_observation())[2]); fwd = np.array([np.cos(yaw0), np.sin(yaw0)])
    out = []
    for k in range(NT):
        await vehicle.receive_observation()
        p = np.asarray(loc_s.get_last_gym_observation(), dtype=float); v = np.asarray(vel_s.get_last_gym_observation(), dtype=float)
        out.append((k * 0.05, float(np.dot(v[:2], fwd)), float(np.dot((p - p0)[:2], fwd)), native.get_control().gear))
        await wrapped.apply_action(seq_control(k))
        await world.step()
    vehicle.close()
    o = np.array(out)
    g1 = o[np.argmax(o[:, 3] >= 1), 0] if np.any(o[:, 3] >= 1) else float("nan")
    def tv(x):
        return o[np.argmax(o[:, 1] > x), 0] if np.any(o[:, 1] > x) else float("nan")
    print("SEQ %s: gear>=1 first at t=%.2f | t(v>1)=%.2f t(v>10)=%.2f t(v>15)=%.2f | min signed dist %.3f m | dist at t=5.0: %.2f m | v at t=5.0: %.2f" % (
        SEQ, g1, tv(1), tv(10), tv(15), o[:, 2].min(), o[100, 2], o[100, 1]), flush=True)
    if QUIET:
        return
    print("   gear by tick (first 40):", "".join(str(int(g)) if g >= 0 else "R" for g in o[:40, 3]))
    print("   v every 0.25 s:", np.round(o[::5, 1], 1)[:21])

asyncio.run(run())
