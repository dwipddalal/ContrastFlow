"""Run a Cosmos3 policy on the saved initial states of a LIBERO-PRO Swap suite."""

import argparse
import fcntl
import json
import os
import tempfile
from pathlib import Path

from contrastflow.libero_env import DUMMY_ACTION, env_factory, task_init_states, write_libero_config

CAPS = {"libero_spatial_swap": 280, "libero_object_swap": 350, "libero_goal_swap": 380, "libero_10_swap": 520}


def rollout(session, url, task, task_id, trials, states, cap, lock_path):
    import numpy as np
    from libero.libero import get_libero_path
    from libero.libero.envs import SubprocVectorEnv

    from benchmarks.cosmos3.libero_client import request_item, simulator_chunk

    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    env = SubprocVectorEnv([env_factory(bddl, 256, 1000 * task_id + trial, lock_path) for trial in trials])
    try:
        env.reset()
        obs = list(env.set_init_state(np.stack([states[i] for i in trials])))
        for _ in range(10):
            obs, _, _, _ = env.step(np.tile(DUMMY_ACTION, (len(trials), 1)))
        obs = list(obs)
        active, success = list(range(len(trials))), [False] * len(trials)
        for step in range(0, cap, 16):
            if not active:
                break
            items = [request_item(obs[i], task.language) for i in active]
            response = session.post(url + "/predict_batch", json={"items": items}, timeout=600)
            response.raise_for_status()
            batch = response.json()["actions"]
            if len(batch) != len(active):
                raise ValueError("Incomplete action response")
            chunks = {i: simulator_chunk(chunk) for i, chunk in zip(active, batch)}
            for h in range(min(16, cap - step)):
                if not active:
                    break
                new_obs, _, dones, infos = env.step(np.stack([chunks[i][h] for i in active]), id=active)
                pending = []
                for i, item, done, info in zip(active, new_obs, dones, infos):
                    obs[i] = item
                    success[i] = bool(info.get("success", done)) if isinstance(info, dict) else bool(done)
                    if not (success[i] or done):
                        pending.append(i)
                active = pending
        return success
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=CAPS, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--server", default="http://127.0.0.1:8000")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument(
        "--data", type=Path, default=Path(__file__).resolve().parents[2] / "third_party/liberopro_swap"
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    import multiprocessing

    import requests

    multiprocessing.set_start_method("spawn", force=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / ".lock").open("a") as lock,
        tempfile.TemporaryDirectory() as config,
        requests.Session() as session,
    ):
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        write_libero_config(str(args.data), config)
        from libero.libero import benchmark

        suite = benchmark.get_benchmark_dict()[args.suite]()
        path = args.output / f"{args.suite}.json"
        record = json.loads(path.read_text()) if path.exists() else {}
        info = session.get(args.server + "/info", timeout=15)
        info.raise_for_status()
        identity = info.json()["contrastflow"]
        if record and record["policy"] != identity:
            raise ValueError("The output already contains results from a different policy")
        rows = record.setdefault("episodes", {})
        record["policy"] = identity
        for task_id in range(10):
            task = suite.get_task(task_id)
            states = task_init_states(task)
            pending = [i for i in range(50) if f"{task_id}/{i}" not in rows]
            for start in range(0, len(pending), args.batch_size):
                trials = pending[start : start + args.batch_size]
                successes = rollout(
                    session,
                    args.server,
                    task,
                    task_id,
                    trials,
                    states,
                    CAPS[args.suite],
                    config + "/egl.lock",
                )
                for trial, success in zip(trials, successes):
                    rows[f"{task_id}/{trial}"] = success
                temp = path.with_suffix(".tmp")
                temp.write_text(json.dumps(record, sort_keys=True) + "\n")
                temp.replace(path)
        print(f"{args.suite} {sum(rows.values())}/{len(rows)} successes")


if __name__ == "__main__":
    main()
