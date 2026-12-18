"""Score a RoboLab-120 run from its episode_results.jsonl file."""

import argparse
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EPISODES_PER_TASK = 10


def load_tasks():
    with (HERE / "tasks.csv").open() as f:
        tasks = {r["task"]: r["difficulty"] for r in csv.DictReader(f)}
    if len(tasks) != 120 or set(tasks.values()) != {"simple", "moderate", "complex"}:
        raise ValueError("Invalid RoboLab-120 task list")
    return tasks


def add_episode(rows, tasks, task, episode, success):
    key = task, episode
    if task not in tasks or type(episode) is not int or not 0 <= episode < EPISODES_PER_TASK:
        raise ValueError(f"Unknown benchmark episode {key}")
    if type(success) is not bool or key in rows:
        raise ValueError(f"Invalid outcome or duplicate record for {key}")
    rows[key] = success


def load_run(path, tasks):
    if path.is_dir():
        path = path / "episode_results.jsonl"
    rows = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            offset = r.get("episode_offset", 0)
            if (type(offset) is not int or offset < 0 or type(r["env_id"]) is not int or r["env_id"] < 0
                    or r["instruction_type"] != "default" or r["run"] != 0 or offset + r["env_id"] != r["episode"]
                    or r["env_name"] != r["task_name"]):
                raise ValueError(f"Unexpected episode protocol in {path} for {r['task_name']}")
            add_episode(rows, tasks, r["task_name"], r["episode"], r["success"])
    return rows


def print_scores(label, rows, tasks):
    total = len(tasks) * EPISODES_PER_TASK
    full = len(rows) == total
    print(f"{label} | {'full benchmark' if full else 'partial'} | {len(rows)}/{total} episodes")
    for group in ("simple", "moderate", "complex", "overall"):
        values = [success for (task, _), success in rows.items() if group == "overall" or tasks[task] == group]
        if values:
            print(f"  {group.capitalize():9} {100 * sum(values) / len(values):5.1f}% ({sum(values)}/{len(values)})")
    return full


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="RoboLab output directory or episode_results.jsonl")
    args = parser.parse_args()
    tasks = load_tasks()
    print_scores(args.run.name, load_run(args.run, tasks), tasks)


if __name__ == "__main__":
    main()
