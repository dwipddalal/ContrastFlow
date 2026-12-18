# π0.5 LIBERO-PRO: parity with the paper runtime

The numbers in the paper come from our original research runtime, a single large evaluator with many ablation modes. This
repository re-implements only the configuration of the paper's LIBERO-PRO row. We checked that the two compute the same thing,
bit for bit, on real LIBERO-PRO observations. All checks ran on CPU (PyTorch bfloat16 model, Mesa software rendering), with the
same checkpoint, seed and inputs. They are code checks with 1 or 2 environments and 20 to 50 control steps, not evaluations.

## 1. Same inputs, same random state

Inside a run of the original evaluator, at every policy call, the clean sampler (`contrastflow/guidance.py`) was run on the same
observation and the same random state, and every intermediate was compared:

| Run | Calls x envs | Noise | Selected tokens (agent / wrist) | Cleaned maps | v+ (all steps) | v− (guided steps) | Action chunk | RNG state after |
|---|---|---|---|---|---|---|---|---|
| Spatial task 0, ω 2 | 10 x 2 | 10/10 | 10/10, 10/10 | 40/40 | 100/100 | 90/90 | 10/10 | 10/10 |
| Object task 3, ω 2 | 4 x 1 | 4/4 | 4/4, 4/4 | 8/8 | 40/40 | 36/36 | 4/4 | 4/4 |
| Goal task 1, ω 2 | 4 x 1 | 4/4 | 4/4, 4/4 | 8/8 | 40/40 | 36/36 | 4/4 | 4/4 |
| Long task 5, ω 2 | 4 x 1 | 4/4 | 4/4, 4/4 | 8/8 | 40/40 | 36/36 | 4/4 | 4/4 |
| Spatial task 0, base (ω 0) | 6 x 2 | 6/6 | (not used) | (not used) | 60/60 | (none) | 6/6 | 6/6 |

Every entry is bit-identical (maximum absolute difference 0). The selection kept 39 of 256 tokens per camera in every call.

## 2. Two separate processes, every executed action

The original evaluator and `scripts/eval_liberopro.py` ran as separate processes with the same seed. The clean side used
unmodified upstream openpi. Every policy call and every action sent to the simulators was compared:

| Run | Noise draws | Selected tokens | v+ | v− | Action chunks | Executed actions |
|---|---|---|---|---|---|---|
| Spatial task 0, ω 2, 2 envs, 50 steps | 20/20 | 10/10 | 100/100 | 90/90 | 20/20 | 60/60 |
| Same, with the released files and their defaults (shipped register masks and scene files) | 20/20 | 10/10 | 100/100 | 90/90 | 20/20 | 60/60 |
| Spatial task 0, base (ω 0), 2 envs, 30 steps | 12/12 | (not used) | 60/60 | (none) | 12/12 | 40/40 |

All bit-identical.

## 3. Details that matter for exact parity

- **Attention.** The attention used is PaliGemma's prefix self-attention (eager implementation), from the prompt's word tokens
  to the image tokens at LLM layer 12. It is averaged over the 8 heads and the prompt tokens. The action expert's attention is
  not used.
- **Two noise draws per call.** The original evaluator drew one noise tensor for an unguided fallback sample that was never used
  (0 fallbacks in 2,000 episodes), then a second one for the guided flow. The clean code makes the first draw and discards it,
  so the random stream is the same.
- **One process per task group.** The random stream runs through all tasks and batches of a process, so reproducing the paper's
  exact episodes (not only its numbers) also needs its task groups (`scripts/paper_groups.txt`).
- **Robot state.** `pi05_libero` does not use the robot state: there is no state token, and no discretised state in the prompt.
- **Guided dimensions.** ω applies to all 32 action dimensions, including the gripper and the zero-padded dimensions. The padded
  dimensions are never executed, but they feed into the next Euler step.

## 4. Attention-sink masks

The original runtime derived two 16 x 16 boolean masks per suite (agent and wrist camera) from a cache of reference attention
maps. `register_masks/` stores exactly those masks. For each suite, the original code and `contrastflow/sinks.py` give identical
masks from the cache the paper used. We also rebuilt the Goal cache from scratch on CPU, with both the original builder and
`scripts/build_register_cache.py`:
- The two builders agree bit for bit (40 of 40 frames).
- Against the GPU-built cache of the paper run, the attention values differ, because of different kernels and renderers.
- The masks are identical (0 of 256 cells differ on either camera).

## 5. openpi and the checkpoint

- **openpi.** The paper runtime used a copy of openpi whose closest upstream commit is `fdc03f527881cdfc8ae1a168ed6a20c60edbbbcc`.
  That copy adds code to return attention maps, plus training-only changes. This repository needs none of these changes: it
  reads the attention itself and runs on unmodified upstream openpi at that commit. openpi's `transformers_replace` files are
  used as upstream ships them.
- **Checkpoint.** Re-converting the official `pi05_libero` JAX checkpoint with openpi's script (bfloat16) gives 811 of 812 tensors
  bit-identical to the checkpoint used in the paper, and an identical `config.json`. The one exception is the action expert's
  `lm_head`, which the converter initialises randomly and the policy never uses. The normalisation statistics
  (`assets/physical-intelligence/libero/norm_stats.json`) are the JAX checkpoint's own; copy them next to the converted model.

## 6. Not verified

- **GPU bit-parity** was not tested. On GPU both implementations use the same eager kernels. One difference: the clean code reuses
  the attention pass's key-value cache for v+, where the original ran an identical second prefix pass.
- **Environments finishing at different times inside a batch** did not occur in these short runs. That code is a line-for-line
  copy of the original loop.
- **Re-running the 2,000 paper episodes** with this code was not done: it would repeat an existing evaluation. Exact
  re-creation would also need the same GPU models.
