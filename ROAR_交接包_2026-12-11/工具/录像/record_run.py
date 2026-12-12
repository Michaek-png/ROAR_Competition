"""Record the official flow: runs the repo's unmodified competition_runner.evaluate_solution on a submission dir and
records every camera frame (piped to ffmpeg) plus per-tick telemetry.  The solution is the submission's own class; the
subclass below only reads the sensors it was given and then delegates to it, so the driving is unchanged.

usage: record_run.py <submission_dir> <repo_code_dir> <out_prefix> <ffmpeg_exe>"""
import asyncio
import subprocess
import sys
import time

import numpy as np

sub_dir, repo, out, ffmpeg = sys.argv[1:5]
sys.path.insert(0, repo)
sys.path.insert(0, sub_dir)
import carla  # noqa: E402
import roar_py_carla  # noqa: E402
import submission  # noqa: E402

print("submission from:", submission.__file__, flush=True)
import competition_runner as cr  # noqa: E402

print("runner from:", cr.__file__, flush=True)

STATE = {"world": None, "pipe": None, "shape": None}
ROWS = []


class RecSolution(cr.RoarCompetitionSolution):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        # positional order used by competition_runner: waypoints, vehicle, camera, location, velocity, rpy, occupancy, collision
        self._r_cam, self._r_loc, self._r_vel, self._r_rpy, self._r_col = a[2], a[3], a[4], a[5], a[7]

    async def step(self):
        obs = self._r_cam.get_last_observation()
        img = getattr(obs, "image_rgb", None)
        if img is None:
            img = np.asarray(obs.get_image())
        img = np.ascontiguousarray(np.asarray(img)[:, :, :3], dtype=np.uint8)
        if STATE["pipe"] is None:
            h, w = img.shape[:2]
            STATE["shape"] = (w, h)
            STATE["pipe"] = subprocess.Popen(
                [ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % (w, h),
                 "-r", "20", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf", "15", "-pix_fmt", "yuv420p",
                 out + "_raw.mp4"],
                stdin=subprocess.PIPE, stderr=open(out + "_ffmpeg.log", "wb"))
            print("camera frame", img.shape, img.dtype, flush=True)
        STATE["pipe"].stdin.write(img.tobytes())
        loc = np.asarray(self._r_loc.get_last_gym_observation(), dtype=np.float64)
        vel = np.asarray(self._r_vel.get_last_gym_observation(), dtype=np.float64)
        rpy = np.asarray(self._r_rpy.get_last_gym_observation(), dtype=np.float64)
        imp = float(np.linalg.norm(self._r_col.get_last_observation().impulse_normal))
        t = float(STATE["world"].last_tick_elapsed_seconds)
        ctrl = await super().step()
        c = ctrl if isinstance(ctrl, dict) else {}
        ROWS.append((t, loc[0], loc[1], loc[2], vel[0], vel[1], vel[2], rpy[0], rpy[1], rpy[2],
                     float(c.get("throttle", np.nan)), float(c.get("steer", np.nan)), float(c.get("brake", np.nan)),
                     float(c.get("hand_brake", np.nan)), float(c.get("reverse", np.nan)),
                     float(getattr(self, "idx", -1)), imp))
        return ctrl


async def main():
    client = carla.Client("127.0.0.1", 2000)
    client.set_timeout(30.0)
    inst = roar_py_carla.RoarPyCarlaInstance(client)
    world = inst.world
    world.set_control_steps(0.05, 0.005)
    world.set_asynchronous(False)
    STATE["world"] = world
    wps = world.maneuverable_waypoints
    wp = np.array([w.location for w in wps])
    wp_width = np.array([w.lane_width for w in wps])
    t0 = time.time()
    res = await cr.evaluate_solution(world, RecSolution, max_seconds=5000, enable_visualization=False)
    wall = time.time() - t0
    if STATE["pipe"] is not None:
        STATE["pipe"].stdin.close()
        STATE["pipe"].wait()
    cols = ["t", "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "throttle", "steer", "brake", "hand_brake",
            "reverse", "ci", "impulse"]
    arr = np.array(ROWS, dtype=np.float64)
    np.savez(out + "_telemetry.npz", data=arr, cols=np.array(cols), wp=wp, wp_width=wp_width,
             elapsed=float(res["elapsed_time"]) if res else np.nan, frame_wh=np.array(STATE["shape"] or (0, 0)))
    print("FRAMES %d  max impulse %.1f  ticks with impulse>0: %d" % (len(ROWS), float(arr[:, -1].max()), int((arr[:, -1] > 0).sum())), flush=True)
    print("OFFICIAL RESULT:", res, "wall %.0f s" % wall, flush=True)


asyncio.run(main())
