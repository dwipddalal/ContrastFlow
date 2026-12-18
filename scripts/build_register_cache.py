"""Build the attention-sink ("register") cache of one LIBERO-PRO suite.

Same procedure as the caches behind the paper's LIBERO-PRO row (our original cache builder with
language attention and BDDL prompts, every RNG seeded with 7): for each task of the suite, start from init state 0, wait 10 steps, then
take 4 frames 5 control steps apart using OpenPI's checkpoint sampler to advance the scene. Each frame stores
the prompt-token -> prefix attention of all 18 LLM layers, [1, L, 1, H, Q, P]. The runtime only keeps
two 16 x 16 boolean masks from it (contrastflow/sinks.py: positions that spike in >= half of the
frame x layer samples).

  python scripts/build_register_cache.py --suite libero_object_swap --checkpoint <pi05_libero_pytorch> \\
      --out_path caches/cache_libero_object_swap_lang.pt

The masks of the paper run are already in register_masks/; rebuilding is only needed for another
checkpoint or another suite.

--compact writes only the two masks (about 1 kB) instead of the full cache (100 - 190 MB).
Note: the cache prompts are the BDDL "(:language ...)" strings (--prompt bddl, as for the paper
caches), while the evaluation uses the benchmark's task.language; they differ on some object and
goal tasks. The values depend on the GPU / CPU kernels and the renderer, the masks much less.
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import random
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from contrastflow.libero_env import DUMMY_ACTION, task_init_states, write_libero_config  # noqa: E402


def bddl_language(bddl_path: Path, fallback: str) -> str:
    m = re.search(r"\(:language\s+([^)]+)\)", bddl_path.read_text(), re.IGNORECASE)
    return m.group(1).strip() if m else fallback


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--suite", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--config", default="pi05_libero")
    p.add_argument("--liberopro_data", default=str(Path(__file__).resolve().parent.parent / "third_party" / "liberopro_swap"))
    p.add_argument("--out_path", required=True)
    p.add_argument("--task_ids", default="all")
    p.add_argument("--frames_per_task", type=int, default=4)
    p.add_argument("--step_stride", type=int, default=5)
    p.add_argument("--num_steps", type=int, default=10)
    p.add_argument("--num_steps_wait", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--prompt", choices=["bddl", "task"], default="bddl")
    p.add_argument("--compact", action="store_true", help="save only the two register masks")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    out = Path(args.out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_libero_config(args.liberopro_data, str(out.parent / f".libero_config_{args.suite}"))
    mp.set_start_method("spawn", force=True)
    import numpy as np
    import torch
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from contrastflow.guidance import encode_prefix, prompt_query_positions
    from contrastflow.policy import decode_actions, load_policy, make_observation, policy_inputs
    from contrastflow.sinks import register_masks_from_entries

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    t0 = time.time()
    policy, model, device = load_policy(args.checkpoint, args.config, args.device)
    H, D = model.config.action_horizon, model.config.action_dim

    suite = benchmark.get_benchmark_dict()[args.suite]()
    task_ids = range(suite.n_tasks) if args.task_ids == "all" else [int(x) for x in args.task_ids.split(",")]
    entries = []
    for tid in task_ids:
        task = suite.get_task(tid)
        bddl = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
        prompt = bddl_language(bddl, task.language) if args.prompt == "bddl" else task.language
        env = OffScreenRenderEnv(bddl_file_name=str(bddl), camera_heights=256, camera_widths=256)
        env.seed(args.seed)
        env.reset()
        obs = env.set_init_state(task_init_states(task)[0])
        for _ in range(args.num_steps_wait):
            obs, _, _, _ = env.step(DUMMY_ACTION)
        for _ in range(args.frames_per_task):
            observation, batched = make_observation(policy, [policy_inputs(obs)], prompt, device)
            with torch.no_grad():
                noise = model.sample_noise((1, H, D), device)
                _, _, _, layout, attn = encode_prefix(model, observation, output_attentions=True)
                q = prompt_query_positions(observation.tokenized_prompt[0].tolist(),
                                           observation.tokenized_prompt_mask[0].tolist(), *layout["lang_span"])
                pa = attn.detach().cpu()                                  # [L, 1, H, P, P]
                entries.append({"layout": {**layout, "prefix_len": int(layout["lang_span"][1])},
                                "denoise_attn": pa[:, 0][:, :, q, :][None, :, None],   # [1, L, 1, H, Q, P]
                                "attn_source": "language", "query_positions": q, "prompt": prompt})
                del attn, pa
                x = model.sample_actions(device, observation, noise=noise, num_steps=args.num_steps)
            actions = decode_actions(policy, batched, x)[0]
            done = False
            for a in actions[:args.step_stride]:
                obs, _, done, _ = env.step(a.tolist())
                if done:
                    break
            if done:
                break
        env.close()
        print(f"[cache] {args.suite} task {tid}: {len(entries)} frames", flush=True)

    masks = register_masks_from_entries(entries)
    if args.compact:
        torch.save({"register_masks": masks, "suite": args.suite, "n_frames": len(entries)}, str(out))
    else:
        torch.save(entries, str(out))
    print(f"[cache] saved {len(entries)} frames -> {out} ({time.time() - t0:.0f} s); register positions: "
          f"agent {int(masks[0].sum())}, wrist {int(masks[1].sum())}", flush=True)


if __name__ == "__main__":
    main()
