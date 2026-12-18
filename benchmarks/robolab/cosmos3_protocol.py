"""Episode slots and simulator batch sizes for Cosmos3 on RoboLab-120."""

import csv
import json
from pathlib import Path

CONFIGURATION = "c3v11_d3pa1_e30"
TASK_LIST = Path(__file__).with_name("tasks.csv")


def recorded_batches(tasks):
    batches = []
    seen = set()
    with TASK_LIST.open() as f:
        for row in csv.DictReader(f):
            task = row["task"]
            sizes = tuple(int(s) for s in row["cosmos3_batch_sizes"].split())
            if task in seen or sizes not in ((2, 8), (2, 2, 2, 2, 2)):
                raise ValueError(f"Invalid Cosmos3 batch schedule for {task}")
            seen.add(task)
            offset = 0
            for size in sizes:
                batches.append((task, offset, size))
                offset += size
    if seen != set(tasks):
        raise ValueError("Cosmos3 batch schedule does not match the benchmark task list")
    return sorted(batches)


def batch_directory(output, offset, size):
    return output / "batches" / f"slots_{offset}_{offset + size - 1}"


def collect_batch_results(output, batches, previous):
    """Recover saved native rows after an interruption and publish one benchmark result file."""
    allowed = set(batches)
    new = {}
    for offset, size in sorted({(offset, size) for _, offset, size in batches}):
        path = batch_directory(output, offset, size) / "episode_results.jsonl"
        if not path.exists():
            continue
        with path.open() as f:
            seen = set()
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                task, local = row["task_name"], row["episode"]
                if ((task, offset, size) not in allowed or type(local) is not int or not 0 <= local < size
                        or local != row["env_id"] or row["run"] != 0 or row["env_name"] != task
                        or row["instruction_type"] != "default" or type(row["success"]) is not bool):
                    raise ValueError(f"Unexpected simulator row in {path}")
                key = task, offset + local
                if key in seen or key in new or (key in previous and previous[key] != row["success"]):
                    raise ValueError(f"Conflicting or duplicate simulator row for {key}")
                seen.add(key)
                if key not in previous:
                    new[key] = dict(row, episode=offset + local, episode_offset=offset)
    if new:
        path = output / "episode_results.jsonl"
        temp = path.with_suffix(".tmp")
        with temp.open("w") as f:
            if path.exists():
                contents = path.read_text()
                f.write(contents)
                if contents and not contents.endswith("\n"):
                    f.write("\n")
            for key in sorted(new):
                f.write(json.dumps(new[key]) + "\n")
        temp.replace(path)
    return {**previous, **{key: row["success"] for key, row in new.items()}}
