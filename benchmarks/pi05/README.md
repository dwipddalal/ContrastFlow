# π0.5

ContrastFlow uses π0.5-DROID (joint position) on RoboLab-120 and π0.5-LIBERO on the four LIBERO-PRO Swap suites. π0.5 is a
vision-language-action model: a PaliGemma vision-language tower and a flow-matching action expert.

## Main paper results

Table 1 reports success rates by RoboLab task difficulty and LIBERO-PRO suite.

| RoboLab-120 | Simple | Moderate | Complex | Overall |
|---|---:|---:|---:|---:|
| Base π0.5-DROID | 30.6% | 27.2% | 13.5% | 27.1% |
| ContrastFlow | 35.5% | 34.4% | 25.3% | 33.7% |

| LIBERO-PRO Swap | Spatial | Object | Goal | Long | Overall |
|---|---:|---:|---:|---:|---:|
| Base π0.5-LIBERO | 50.0% | 17.8% | 34.4% | 5.2% | 26.9% |
| ContrastFlow | 56.0% | 24.0% | 40.6% | 11.8% | 33.1% |

## Install openpi

Use Python 3.11 and the pinned upstream revision of openpi. The ContrastFlow code runs on unmodified openpi.

```bash
git clone https://github.com/Physical-Intelligence/openpi.git
cd openpi && git checkout fdc03f527881cdfc8ae1a168ed6a20c60edbbbcc
GIT_LFS_SKIP_SMUDGE=1 uv sync && GIT_LFS_SKIP_SMUDGE=1 uv pip install -e .
# openpi's own PyTorch step: patch transformers with openpi's replacement files
cp -r src/openpi/models_pytorch/transformers_replace/* .venv/lib/python3.11/site-packages/transformers/
```

Tested with PyTorch 2.7.1 (CUDA 12.6) and transformers 4.53.2 on Linux with NVIDIA GPUs. The exact package set of the paper's
LIBERO-PRO run is in [`env/requirements-freeze.txt`](../../env/requirements-freeze.txt).

## Checkpoints

We do not redistribute weights. Both checkpoints are openpi's official JAX checkpoints (public buckets, no account needed),
converted to PyTorch with openpi's script.

**π0.5-LIBERO** (LIBERO-PRO):

```bash
cd openpi
CK=$(uv run python -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets/checkpoints/pi05_libero'))")
uv run examples/convert_jax_model_to_pytorch.py --checkpoint_dir $CK --config_name pi05_libero \
    --output_path ${CK}_pytorch --precision bfloat16
cp -r $CK/assets ${CK}_pytorch/      # normalisation statistics; the converter does not copy them from this layout
export CKPT=${CK}_pytorch
```

The conversion is exact: we re-converted the checkpoint and 811 of its 812 tensors are bit-identical to the one used in the
paper. The exception is the action expert's `lm_head`, which the converter initialises randomly and the policy never uses.

**π0.5-DROID joint position** (RoboLab-120): the conversion and the policy server are in the
[RoboLab-120 guide](../robolab/README.md#policy-server).

## Method

Each policy call (one action chunk) does the following:

1. **Attention.** Encode the prefix (the camera images and the prompt) with PaliGemma. Take the self-attention from the prompt's
   word tokens to each camera's 16 × 16 image tokens at LLM layer 12, averaged over the 8 heads and the prompt tokens.
2. **Sink filter** ([`contrastflow/sinks.py`](../../contrastflow/sinks.py)). Zero the fixed attention-sink positions of each
   camera ([`register_masks/`](../../register_masks)), replace isolated spikes with their neighbours' mean, then apply a light
   3 × 3 blur.
3. **Evidence tokens.** Smooth each map with a 5 × 5 box filter and select the top ρ = 15 % of tokens, separately in each camera.
4. **Masked prefix.** Encode the prefix again with the input embeddings of those tokens set to zero. The pad mask and positions are
   unchanged.
5. **Guided flow.** Run 10 Euler steps from Gaussian noise. The first step uses v+ only. Every later step uses
   v = v+ + ω (v+ − v−) on all 32 action dimensions, with ω = 2 on LIBERO-PRO. On RoboLab-120, ω = 1 and the masked velocity is
   scaled per observation (details in the [RoboLab-120 guide](../robolab/README.md#policy-server)).
6. **Execution.** On LIBERO-PRO, execute the first 5 actions of the chunk, then replan. On RoboLab-120, execute all 15.

[Sampler code](../../contrastflow/guidance.py)

## Running LIBERO-PRO

Set up the simulator first ([LIBERO-PRO guide](../liberopro/README.md)), in the same environment as openpi. Rendering uses EGL
on the GPU (`export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl`). One evaluation process runs 8 simulators of one task in parallel and
needs about 25 GB of GPU memory.

```bash
# ContrastFlow (paper defaults: omega 2, rho 0.15, layer 12, both cameras, 10 Euler steps, replan 5, seed 7)
python scripts/eval_liberopro.py --suite libero_spatial_swap --task_ids all --checkpoint $CKPT --out_dir runs/contrastflow

# Score this ContrastFlow run
python scripts/score.py --run runs/contrastflow
```

The suites are `libero_spatial_swap`, `libero_object_swap`, `libero_goal_swap` and `libero_10_swap` (Long). Episodes are capped at
350 control steps, or 500 for Long. Each episode writes one JSON line to `<out_dir>/<suite>/results.jsonl`. A restarted run skips
the trials it already has.

To use the paper's process layout (the task groups in [`scripts/paper_groups.txt`](../../scripts/paper_groups.txt), one process
each):

```bash
CKPT=$CKPT OUT=runs/contrastflow OMEGA=2 bash scripts/run_paper.sh
```

The register masks of the paper run ship in `register_masks/`. To rebuild them for another checkpoint, use
`scripts/build_register_cache.py`, which follows the same procedure.

**Faster, more parallel LIBERO evaluation.** The evaluator here runs 8 environments per process, as in the paper run. For a
larger parallel setup (up to 50 LIBERO or LIBERO-PRO environments in one `SubprocVectorEnv` with batched policy calls), see
our [Anchor-Align](https://github.com/dwipddalal/Anchor-Align) repository:
[`experiments/robot/libero/run_libero_eval_batched.py`](https://github.com/dwipddalal/Anchor-Align/blob/main/experiments/robot/libero/run_libero_eval_batched.py)
and [`experiments/robot/libero_pro/run_libero_pro_eval.py`](https://github.com/dwipddalal/Anchor-Align/blob/main/experiments/robot/libero_pro/run_libero_pro_eval.py).
They are written for Anchor-Align's policy, so they serve as a template for the parallel setup. A different batch size also
changes how the noise stream is split across episodes, so individual outcomes will differ from the paper run.

## Running RoboLab-120

The π0.5 policy server and the simulator runner are in the [RoboLab-120 guide](../robolab/README.md).

## Verification

CPU checks on all four LIBERO-PRO suites produced the same selected tokens, velocities and executed actions as the paper runtime.
On RoboLab-120, for two synthetic observations with the same noise, the original runtime and this server returned
bit-identical action chunks.
[Parity checks](../../docs/PARITY.md) · [LIBERO-PRO evaluation protocol and hardware](../../docs/PROVENANCE.md)
