"""Score the suite JSON files written by the Cosmos3 LIBERO-PRO Swap runner."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from scripts.score import SUITES, table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="output directory from run_liberopro")
    args = parser.parse_args()
    slots = {f"{task}/{trial}": (task, trial) for task in range(10) for trial in range(50)}
    rows = {}
    policy = None
    for suite in SUITES:
        path = args.run / f"{suite}.json"
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if policy is not None and record["policy"] != policy:
            raise ValueError(f"Different policy in {path}")
        policy = record["policy"]
        for key, success in record["episodes"].items():
            if key not in slots or type(success) is not bool:
                raise ValueError(f"Invalid episode {key} in {path}")
            task, trial = slots[key]
            rows[suite, task, trial] = success
    if not rows:
        parser.error(f"No Cosmos3 LIBERO-PRO episodes found in {args.run}")
    total = len(SUITES) * len(slots)
    coverage = "full benchmark" if len(rows) == total else "partial"
    table(rows, f"Cosmos3 LIBERO-PRO Swap | {coverage} | {len(rows)}/{total} episodes")


if __name__ == "__main__":
    main()
