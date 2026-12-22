"""Run the 120 RoboLab benchmark tasks with ten episode slots each and the default instruction."""

import argparse
from collections import Counter
import fcntl
import json
from pathlib import Path

from cosmos3_protocol import CONFIGURATION, batch_directory, collect_batch_results, recorded_batches
from score import EPISODES_PER_TASK, load_run, load_tasks, print_scores


def configure_cameras(cfg):
    policy_cameras = ("over_shoulder_left_camera", "wrist_cam")
    for name in policy_cameras:
        camera = getattr(cfg.scene, name)
        camera.width, camera.height = 448, 252
    for name in dir(cfg.scene):
        sensor = getattr(cfg.scene, name)
        if name not in policy_cameras and all(hasattr(sensor, field) for field in ("data_types", "width", "height")):
            sensor.width, sensor.height = 64, 36
    return cfg


def run(args, output):
    tasks = load_tasks()
    results = output / "episode_results.jsonl"
    previous = load_run(results, tasks) if results.exists() else {}
    manifest = output / "policy.json"
    if not manifest.exists() and (previous or any(p.stat().st_size for p in output.glob("batches/*/episode_results.jsonl"))):
        raise ValueError("The existing results have no policy.json to identify their checkpoint and method")
    if manifest.exists():
        identity = json.loads(manifest.read_text())
        saved_model = "cosmos3" if identity.get("model") == "Cosmos3-Nano-Policy-DROID" else "pi05"
        if saved_model != args.model:
            raise ValueError(f"The output belongs to {saved_model}, but --model selected {args.model}")
        if args.model == "cosmos3" and identity.get("configuration") != CONFIGURATION:
            raise ValueError("This output belongs to a different Cosmos3 guidance configuration")

    if args.model == "cosmos3":
        batches = recorded_batches(tasks)
        previous = collect_batch_results(output, batches, previous)
        missing_batches = []
        for task, offset, size in batches:
            done = sum((task, slot) in previous for slot in range(offset, offset + size))
            if done == 0:
                missing_batches.append((task, offset, size))
            elif done < size:
                print(f"Preserving incomplete batch {task}, slots {offset} to {offset + size - 1}", flush=True)
        pending = sorted({task for task, _, _ in missing_batches})
    else:
        counts = Counter(task for task, _ in previous)
        pending = [task for task in tasks if counts[task] == 0]
        partial = [task for task in tasks if 0 < counts[task] < EPISODES_PER_TASK]
        if partial:
            print("Preserving incomplete task batches in this output: " + ", ".join(partial), flush=True)

    if pending:
        def check_identity(identity):
            if args.model == "cosmos3" and identity.get("configuration") != CONFIGURATION:
                raise ValueError("Expected the corrected same-state Cosmos3 RoboLab server")
            if manifest.exists():
                if json.loads(manifest.read_text()) != identity:
                    raise ValueError("This output directory belongs to a different checkpoint or method")
            else:
                temp = manifest.with_suffix(".tmp")
                temp.write_text(json.dumps(identity, sort_keys=True, indent=2) + "\n")
                temp.replace(manifest)

        import cv2  # RoboLab loads OpenCV before Isaac Lab.
        from isaaclab.app import AppLauncher
        from robolab.eval.runner import add_common_eval_args, run_evaluation

        sim_parser = argparse.ArgumentParser()
        add_common_eval_args(sim_parser)
        AppLauncher.add_app_launcher_args(sim_parser)
        sim = sim_parser.parse_args(["--headless"])
        sim.enable_cameras = True
        sim.num_envs, sim.num_runs = EPISODES_PER_TASK, 1
        sim.instruction_type, sim.video_mode = "default", "sensor"
        sim.task, sim.output_folder_name = pending, str(output)
        app = AppLauncher(sim).app
        try:
            import robolab.constants
            from robolab.core.environments import runtime
            from robolab.core.environments.factory import get_envs
            from robolab.registrations.droid.auto_env_registrations_jointpos import auto_register_droid_envs

            robolab.constants.ENABLE_SUBTASK_PROGRESS_CHECKING = sim.enable_subtask
            cameras = None
            if args.model == "cosmos3":
                from robolab.registrations.droid.camera_presets import WRIST_LEFT_RIGHT_HEAD
                cameras = WRIST_LEFT_RIGHT_HEAD
            auto_register_droid_envs(task_dirs=sim.task_dirs, task=pending, cameras=cameras)
            registered = get_envs(task=pending)
            if sorted(registered) != sorted(pending):
                raise ValueError("Installed RoboLab task registrations differ from the benchmark task list")
            if args.model == "cosmos3":
                from cosmos3_client import BatchedCosmos3Client

                for task, offset, size in missing_batches:
                    sim.task = [task]
                    sim.num_envs = size
                    sim.output_folder_name = str(batch_directory(output, offset, size))
                    run_evaluation(sim, policy="cosmos3_batched",
                                   client_factory=lambda _, task=task, offset=offset: BatchedCosmos3Client(
                                       args.host, args.port, task, check_identity, episode_offset=offset))
            else:
                from client import BatchedRoboLabClient

                parse_cfg = runtime.parse_env_cfg
                runtime.parse_env_cfg = lambda *a, **kw: configure_cameras(parse_cfg(*a, **kw))
                try:
                    run_evaluation(sim, policy="pi05_batched",
                                   client_factory=lambda _: BatchedRoboLabClient(args.host, args.port, check_identity))
                finally:
                    runtime.parse_env_cfg = parse_cfg
        finally:
            app.close()
            if args.model == "cosmos3":
                collect_batch_results(output, batches, previous)
    rows = load_run(results, tasks)
    if not print_scores("RoboLab-120", rows, tasks):
        raise SystemExit("Incomplete RoboLab-120 coverage")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directory for this policy's benchmark results")
    parser.add_argument("--model", choices=("pi05", "cosmos3"), default="pi05")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".benchmark.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.exit(1, f"A benchmark runner already owns {output}\n")
        run(args, output)


if __name__ == "__main__":
    main()
