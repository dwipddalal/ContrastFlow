"""Evaluate pi0.5 + ContrastFlow on a LIBERO-PRO swap suite (batched envs, one process).

Paper setting (Table 1, LIBERO-PRO swap): omega 2, rho 0.15 on the agent and wrist cameras,
layer 12, 10 Euler steps (first unguided), replan every 5 actions, 350 steps (libero_10: 500),
10 wait steps, seed 7, 8 envs per batch, 50 trials per task, original (non-BDDL) prompts.

  python scripts/eval_liberopro.py --suite libero_spatial_swap --task_ids 0,2,3 \\
      --checkpoint <pi05_libero_pytorch> --out_dir runs/contrastflow

By default the attention-sink masks come from register_masks/ and the scenes from
third_party/liberopro_swap/ (both as used for the paper).

Writes one JSON line per episode to <out_dir>/<suite>/results.jsonl. Trials already in that
file are skipped (note: resumed trials get a different noise stream than an uninterrupted run).

Reproducing the paper's episodes exactly also needs the paper's process layout: the torch RNG is
seeded once per process and its stream runs through all tasks and batches of that process, so run
each task group of scripts/paper_groups.txt as its own process (scripts/run_paper.sh).
"""
from __future__ import annotations

import argparse
import collections
import fcntl
import json
import multiprocessing as mp
import os
import random
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from contrastflow.libero_env import DUMMY_ACTION, env_factory, task_init_states, write_libero_config  # noqa: E402

MAX_STEPS = {"libero_spatial_swap": 350, "libero_object_swap": 350, "libero_goal_swap": 350, "libero_10_swap": 500}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True, choices=sorted(MAX_STEPS))
    p.add_argument("--task_ids", default="all", help="comma list, or 'all'")
    p.add_argument("--num_trials", type=int, default=50)
    p.add_argument("--checkpoint", required=True, help="pi05_libero_pytorch directory")
    p.add_argument("--config", default="pi05_libero")
    p.add_argument("--register_cache", default=None,
                   help="attention-sink masks of this suite (default: register_masks/register_masks_<suite>.pt, "
                        "the masks of the paper run); a full cache from build_register_cache.py also works")
    p.add_argument("--liberopro_data", default=str(REPO / "third_party" / "liberopro_swap"),
                   help="folder with bddl_files/ and init_files/ (default: the swap files shipped in third_party/)")
    p.add_argument("--out_dir", required=True)
    # method
    p.add_argument("--omega", type=float, default=2.0, help="contrastive guidance weight")
    p.add_argument("--rho", type=float, default=0.15, help="fraction of each camera's tokens deleted in v-")
    p.add_argument("--layer", type=int, default=12, help="LLM layer of the prompt -> image attention")
    p.add_argument("--cameras", default="agent,wrist", help="cameras whose tokens are deleted: agent,wrist | agent")
    p.add_argument("--num_steps", type=int, default=10, help="Euler steps of the action flow")
    p.add_argument("--zero_init_k", type=int, default=1, help="first unguided Euler steps")
    # protocol
    p.add_argument("--max_steps", type=int, default=None, help="default: 350, libero_10_swap 500")
    p.add_argument("--num_steps_wait", type=int, default=10)
    p.add_argument("--replan_steps", type=int, default=5)
    p.add_argument("--batch_envs", type=int, default=8)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--device", default=None, help="torch device (default: cuda if available)")
    p.add_argument("--egl_lock", default=os.path.join(tempfile.gettempdir(), "libero_egl_init.lock"))
    args = p.parse_args(argv)
    if args.omega == 0 or args.zero_init_k >= args.num_steps:
        p.error("ContrastFlow requires a nonzero --omega and at least one guided step")
    return args


def rollout_batch(task, trials, init_states, cf, policy, device, prompt, args, vector_env_cls):
    """Run len(trials) episodes of one task in parallel envs. Returns [(success, n_chunks)]."""
    import numpy as np
    from libero.libero import get_libero_path
    from contrastflow.policy import decode_actions, make_observation, policy_inputs

    B = len(trials)
    bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    vec = vector_env_cls([env_factory(bddl, 256, args.seed, args.egl_lock) for _ in range(B)])
    vec.reset()
    obs = vec.set_init_state(np.stack([init_states[t % len(init_states)] for t in trials]))
    queues = [collections.deque() for _ in range(B)]
    done, n_chunks = [False] * B, [0] * B
    for t in range(args.max_steps + args.num_steps_wait):
        if t < args.num_steps_wait:                       # let the objects settle
            obs, _, _, _ = vec.step(np.tile(DUMMY_ACTION, (B, 1)))
            continue
        need = [i for i in range(B) if not done[i] and len(queues[i]) == 0]
        if need:                                          # one batched policy call for the envs that need a chunk
            observation, batched = make_observation(policy, [policy_inputs(obs[i]) for i in need], prompt, device)
            chunks = decode_actions(policy, batched, cf.sample(observation, device))
            for i, a in zip(need, chunks):
                for k in range(min(args.replan_steps, a.shape[0])):
                    queues[i].append(a[k])
                n_chunks[i] += 1
        actions = np.zeros((B, 7), np.float32)            # finished envs get zero actions
        for i in range(B):
            if not done[i] and queues[i]:
                actions[i] = queues[i].popleft()
        obs, _, dones, _ = vec.step(actions)
        for i in range(B):
            if not done[i] and bool(dones[i]):
                done[i] = True                            # LIBERO's done = task success
        if all(done):
            break
    try:
        vec.close()
    except Exception:
        pass
    return list(zip(done, n_chunks))


def main(argv=None):
    args = parse_args(argv)
    args.max_steps = args.max_steps or MAX_STEPS[args.suite]
    args.register_cache = args.register_cache or str(REPO / "register_masks" / f"register_masks_{args.suite}.pt")
    out = Path(args.out_dir) / args.suite
    out.mkdir(parents=True, exist_ok=True)
    write_libero_config(args.liberopro_data, str(out / ".libero_config"))   # before any LIBERO import
    mp.set_start_method("spawn", force=True)              # forked workers inherit a broken EGL state

    import numpy as np
    import torch
    from libero.libero import benchmark
    from libero.libero.envs import SubprocVectorEnv
    from contrastflow.guidance import ContrastFlow
    from contrastflow.policy import load_policy
    from contrastflow.sinks import load_register_masks

    # Seed before the model is built: on GPU the noise comes from the CUDA generator; on CPU the
    # stream also includes the parameter-initialisation draws made while constructing the model.
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    register_masks = load_register_masks(args.register_cache)
    policy, model, device = load_policy(args.checkpoint, args.config, args.device)
    cams = {"agent": 0, "wrist": 1}
    cf = ContrastFlow(model, register_masks, omega=args.omega, rho=args.rho, layer=args.layer,
                      cameras=tuple(cams[c] for c in args.cameras.split(",")),
                      num_steps=args.num_steps, zero_init_k=args.zero_init_k)

    results = out / "results.jsonl"
    done = set()
    if results.exists():
        for line in results.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                done.add((int(r["task_id"]), int(r["trial"])))
    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = range(suite.n_tasks) if args.task_ids == "all" else [int(x) for x in args.task_ids.split(",")]
    for tid in task_ids:
        task = suite.get_task(tid)
        prompt = task.language                            # the original (non-BDDL) instruction
        init_states = task_init_states(task)
        trials = [tr for tr in range(args.num_trials) if (tid, tr) not in done]
        for c0 in range(0, len(trials), args.batch_envs):
            chunk = trials[c0:c0 + args.batch_envs]
            t0 = time.time()
            res = rollout_batch(task, chunk, init_states, cf, policy, device, prompt, args, SubprocVectorEnv)
            rows = [{"suite": args.suite, "task_id": tid, "trial": tr, "instruction": prompt, "success": bool(s),
                     "n_chunks": int(n), "omega": args.omega, "rho": args.rho, "layer": args.layer,
                     "cameras": args.cameras, "seed": args.seed, "max_steps": args.max_steps}
                    for tr, (s, n) in zip(chunk, res)]
            with open(results, "a") as f:                 # several processes may append to the same suite file
                fcntl.flock(f, fcntl.LOCK_EX)
                f.write("".join(json.dumps(r) + "\n" for r in rows))
            print(f"[{args.suite} task {tid}] trials {chunk[0]}-{chunk[-1]}: {sum(s for s, _ in res)}/{len(res)} "
                  f"success, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
