"""Score LIBERO-PRO swap results.

Two ways to call it:

    # your own paired CSV with suite, task_id, trial, base_success and contrastflow_success
    python scripts/score.py --csv path/to/paired.csv

    # your own run(s), written by scripts/eval_liberopro.py (one results.jsonl per suite)
    python scripts/score.py --run runs/contrastflow [--ref path/to/saved/reference]

Reports success per suite (k/500 and %) and overall (k/2000). With two arms on the same episodes it also reports
the paired difference, the number of episodes each arm wins, and a 95 % interval from a bootstrap over tasks
(tasks resampled within each suite, 10,000 draws).
"""
import argparse
import csv
import json
import random
from collections import defaultdict
from pathlib import Path

SUITES = ["libero_spatial_swap", "libero_object_swap", "libero_goal_swap", "libero_10_swap"]
NAMES = {"libero_spatial_swap": "Spatial", "libero_object_swap": "Object", "libero_goal_swap": "Goal",
         "libero_10_swap": "Long"}


def load_run(path):
    """{(suite, task_id, trial): success} from <path>/<suite>/results.jsonl (or any *.jsonl below <path>)."""
    rows = {}
    for f in sorted(Path(path).rglob("*.jsonl")):
        for line in f.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if not {"suite", "task_id", "trial", "success"} <= set(r):
                continue
            key = (r["suite"], int(r["task_id"]), int(r["trial"]))
            if key in rows:
                raise SystemExit(f"duplicate episode {key} in {f}")
            rows[key] = int(bool(r["success"]))
    return rows


def load_csv(path):
    base, cf = {}, {}
    with open(path) as f:
        for r in csv.DictReader(f):
            key = (r["suite"], int(r["task_id"]), int(r["trial"]))
            base[key] = int(r["base_success"])
            cf[key] = int(r["contrastflow_success"])
    return base, cf


def table(rows, label):
    out, tot_k, tot_n = [], 0, 0
    for s in SUITES:
        v = [x for (su, _, _), x in rows.items() if su == s]
        if not v:
            out.append(f"{NAMES[s]:>8}: -")
            continue
        tot_k, tot_n = tot_k + sum(v), tot_n + len(v)
        out.append(f"{NAMES[s]:>8}: {100 * sum(v) / len(v):5.1f} %  ({sum(v)}/{len(v)})")
    if tot_n:
        out.append(f"{'Overall':>8}: {100 * tot_k / tot_n:5.1f} %  ({tot_k}/{tot_n})")
    print(f"\n{label}\n" + "\n".join(out))


def paired(a, b, label_a, label_b, draws=10000, seed=0):
    keys = sorted(set(a) & set(b))
    if not keys:
        print("\nno shared episodes: no paired comparison")
        return
    print(f"\nPaired: {label_a} minus {label_b} on {len(keys)} shared episodes")
    rng = random.Random(seed)
    for suites in [[s] for s in SUITES] + [SUITES]:
        by_task = defaultdict(list)
        for k in keys:
            if k[0] in suites:
                by_task[(k[0], k[1])].append(a[k] - b[k])
        if not by_task:
            continue
        diffs = [d for v in by_task.values() for d in v]
        mean = 100 * sum(diffs) / len(diffs)
        wins, losses = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
        tasks_per_suite = defaultdict(list)
        for t in by_task:
            tasks_per_suite[t[0]].append(t)
        boot = []
        for _ in range(draws):
            v = []
            for s, ts in tasks_per_suite.items():
                for _ in ts:
                    v += by_task[rng.choice(ts)]
            boot.append(100 * sum(v) / len(v))
        boot.sort()
        lo, hi = boot[int(0.025 * draws)], boot[int(0.975 * draws) - 1]
        name = NAMES[suites[0]] if len(suites) == 1 else "Overall"
        print(f"{name:>8}: {mean:+5.1f} [{lo:+.1f}, {hi:+.1f}]  wins {wins}, losses {losses}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", help="paired LIBERO-PRO outcomes with base_success and contrastflow_success columns")
    ap.add_argument("--run", help="output folder of scripts/eval_liberopro.py")
    ap.add_argument("--with_base", action="store_true",
                    help="score the saved base column and report the paired difference with --csv")
    ap.add_argument("--ref", help="a saved run folder on the same episodes for a paired comparison")
    args = ap.parse_args()
    if args.csv:
        base, cf = load_csv(args.csv)
        table(cf, "ContrastFlow")
        if args.with_base:
            table(base, "Base policy")
            paired(cf, base, "ContrastFlow", "Base")
    if args.run:
        run = load_run(args.run)
        table(run, f"Run: {args.run}")
        if args.ref:
            ref = load_run(args.ref)
            table(ref, f"Reference: {args.ref}")
            paired(run, ref, "run", "reference")
    if not (args.csv or args.run):
        ap.error("give --csv or --run")


if __name__ == "__main__":
    main()
