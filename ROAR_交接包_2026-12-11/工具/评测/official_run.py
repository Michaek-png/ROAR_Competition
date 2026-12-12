"""Run the repo's own competition_runner.evaluate_solution (camera + occupancy sensors, unmodified) on a given submission dir.
usage: official_run.py <submission_dir> <repo_code_dir>"""
import asyncio, sys, time
sub_dir, repo = sys.argv[1], sys.argv[2]
sys.path.insert(0, repo)
sys.path.insert(0, sub_dir)
import carla, roar_py_carla  # noqa
import submission  # noqa
print("submission from:", submission.__file__, flush=True)
import competition_runner as cr  # noqa
print("runner from:", cr.__file__, flush=True)

async def main():
    client = carla.Client("127.0.0.1", 2000); client.set_timeout(30.0)
    inst = roar_py_carla.RoarPyCarlaInstance(client); world = inst.world
    world.set_control_steps(0.05, 0.005); world.set_asynchronous(False)
    t0 = time.time()
    res = await cr.evaluate_solution(world, cr.RoarCompetitionSolution, max_seconds=5000, enable_visualization=False)
    print("OFFICIAL RESULT:", res, "wall %.0f s" % (time.time() - t0), flush=True)

asyncio.run(main())
