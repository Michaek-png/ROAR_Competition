"""late_test.py <repo_code_dir> <mode> <n_ticks> [camera]
Direct measurement of how often a control message reaches the car one tick late.
The car stands still (brake on); every tick a unique steer value is commanded through the same call the submission uses,
then the control the simulator reports for that tick is compared with the commanded one.
mode: single = one apply_action per tick (what submission.py does);  dup = the same command sent twice (2nd copy differs by 1e-6 brake)."""
import asyncio, sys, time
sys.path.insert(0, sys.argv[1])
import numpy as np
import carla, roar_py_carla, roar_py_interface  # noqa
from infrastructure import RoarCompetitionAgentWrapper  # noqa
MODE = sys.argv[2]; N = int(sys.argv[3]); CAM = len(sys.argv) > 4 and sys.argv[4] == "cam"
THINK_MS = float(sys.argv[5]) if len(sys.argv) > 5 else 0.0   # client-side compute time between observation and command

async def run():
    client = carla.Client("127.0.0.1", 2000); client.set_timeout(20.0)
    inst = roar_py_carla.RoarPyCarlaInstance(client); world = inst.world
    world.set_control_steps(0.05, 0.005); world.set_asynchronous(False)
    wps = world.maneuverable_waypoints
    vehicle = world.spawn_vehicle("vehicle.tesla.model3", wps[0].location + np.array([0, 0, 1]), wps[0].roll_pitch_yaw, True)
    assert vehicle is not None
    cam = None
    if CAM:
        cam = vehicle.attach_camera_sensor(roar_py_interface.RoarPyCameraSensorDataRGB,
                                           np.array([-2.0 * vehicle.bounding_box.extent[0], 0.0, 3.0 * vehicle.bounding_box.extent[2]]),
                                           np.array([0, 10 / 180.0 * np.pi, 0]), image_width=1024, image_height=768)
    vehicle.attach_location_in_world_sensor(); vehicle.attach_velocimeter_sensor(); vehicle.attach_roll_pitch_yaw_sensor()
    if CAM:
        vehicle.attach_occupancy_map_sensor(50, 50, 2.0, 2.0)
    vehicle.attach_collision_sensor(np.zeros(3), np.zeros(3))
    native = vehicle._base_actor
    agent = RoarCompetitionAgentWrapper(vehicle)
    for _ in range(20):
        await world.step()
    await vehicle.receive_observation()
    late = other = 0; late_ticks = []; prev = None; t0 = time.time()
    for k in range(N):
        await vehicle.receive_observation()
        s = ((k * 37) % 201 - 100) / 250.0
        ctrl = {"throttle": 0.0, "steer": s, "brake": 1.0, "hand_brake": 0.0, "reverse": 0, "target_gear": 0}
        if THINK_MS > 0:
            t_end = time.perf_counter() + THINK_MS / 1000.0
            while time.perf_counter() < t_end:
                pass
        await agent.apply_action(ctrl)
        if MODE == "dup":
            c2 = dict(ctrl); c2["brake"] = 0.999999
            await agent.apply_action(c2)
        await world.step()
        got = float(native.get_control().steer)
        if abs(got - s) > 1e-4:
            if prev is not None and abs(got - prev) < 1e-4:
                late += 1; late_ticks.append(k)
            else:
                other += 1
        prev = s
    wall = time.time() - t0
    vehicle.close()
    print("think=%.1fms" % THINK_MS, end=" ")
    print("MODE %s cam=%s ticks=%d late=%d (%.3f%%) other=%d wall=%.0fs (%.1f ms/tick) first late ticks: %s" % (
        MODE, CAM, N, late, 100.0 * late / N, other, wall, 1000 * wall / N, late_ticks[:12]), flush=True)

asyncio.run(run())
