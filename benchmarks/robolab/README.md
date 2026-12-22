# RoboLab-120

Evaluate π0.5-DROID and Cosmos3-Nano-Policy-DROID with ContrastFlow on 120 manipulation tasks in the RoboLab simulator. Each task uses its
default instruction for ten episodes. π0.5 runs the ten environments together. Cosmos3 uses its recorded batches of two or eight. Success is RoboLab's binary task-completion
signal. The overall score is the percentage of successful episodes across all 1,200 rollouts.

| Policy | Simple (640) | Moderate (390) | Complex (170) | Overall (1,200) |
|---|---:|---:|---:|---:|
| Base π0.5-DROID | 30.6% | 27.2% | 13.5% | 27.1% |
| ContrastFlow (π0.5) | **35.5%** | **34.4%** | **25.3%** | **33.7%** |
| Base Cosmos3-Nano-Policy-DROID | 40.6% | 35.4% | 25.3% | 36.8% |
| ContrastFlow (Cosmos3) | **45.5%** | **36.7%** | **32.9%** | **40.8%** |

These success rates are from Table 1. The Cosmos3 base rates are NVIDIA's default-instruction results. [NVIDIA technical report, Table 19](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf#page=68)

The π0.5 policy server is below. The Cosmos3 policy server is in the [Cosmos3 guide](../cosmos3/README.md#policy-servers); the simulator runner and scorer below serve both policies.

## Policy server

Use the Python 3.11 OpenPI environment and the pinned upstream revision in step 1 of the
[π0.5 guide](../pi05/README.md#install-openpi). Set `CF_ROOT` to the absolute path to this ContrastFlow
checkout. From the OpenPI checkout, download RoboLab's π0.5-DROID joint-position checkpoint and convert it to PyTorch.
The converter uses the π0.5-DROID architecture. The server applies the joint-position output transform.

```bash
CK=$(uv run python -c "from openpi.shared import download; print(download.maybe_download('gs://openpi-assets-simeval/pi05_droid_jointpos'))")
uv run python examples/convert_jax_model_to_pytorch.py --checkpoint_dir "$CK" \
    --config_name pi05_droid --output_path "${CK}_pytorch" --precision bfloat16
mkdir -p "${CK}_pytorch/assets/droid"
cp "$CK/assets/droid/norm_stats.json" "${CK}_pytorch/assets/droid/"
JAX_PLATFORMS=cpu .venv/bin/python "$CF_ROOT/benchmarks/robolab/serve.py" --checkpoint "${CK}_pytorch"
```

The simulator renders the left exterior and wrist cameras at 448 × 252 on every control step. The client resizes
each view to 224 × 224 with padding. The server reads both views, seven joint positions, gripper position, and instruction. It
selects the top 15% of each camera's tokens from layer 12 after sink filtering and smoothing. It recomputes the prefix
with the selected embeddings zeroed. The first of ten Euler steps uses the factual velocity. At the remaining steps,
the RoboLab configuration uses `v = v+ + ω (v+ − s v−)` with `ω = 1`. The scale `s = ⟨v+, v−⟩ / max(‖v−‖², 1e−8)`
is computed per observation over its entire action chunk. The output transform converts the seven joint deltas to
absolute joint targets. The client executes all 15 actions before replanning and binarizes the gripper at 0.5.

On a CPU check with the paper checkpoint, two synthetic observations in one batch, and identical policy noise,
the original runtime and this server returned bit-identical 15 × 8 float32 ContrastFlow action chunks.

## Simulator

Use a second terminal and a separate RoboLab environment with Git LFS and FFmpeg installed. Set `CF_ROOT` and
`OPENPI_ROOT` to the absolute paths to the two checkouts. The commands below use the RoboLab revision and Isaac Sim
5.0 stack used for the benchmark. Installation details are in the [upstream RoboLab guide](https://github.com/NVlabs/RoboLab/tree/ad45d4f974725d020f82c2b0d77d78533aeba2b3#getting-started).

```bash
git clone https://github.com/NVlabs/RoboLab.git
cd RoboLab
git checkout ad45d4f974725d020f82c2b0d77d78533aeba2b3
git lfs pull
uv venv --python 3.11
uv sync --extra isaac50
uv pip install --python .venv/bin/python -e "$OPENPI_ROOT/packages/openpi-client"
PYTHONPATH="$PWD" .venv/bin/python "$CF_ROOT/benchmarks/robolab/run.py" --output "$PWD/output/contrastflow"
python "$CF_ROOT/benchmarks/robolab/score.py" --run "$PWD/output/contrastflow"
```

The runner writes `episode_results.jsonl` for the whole benchmark. Cosmos3 also keeps each batch’s native rows and records the offset used to number its episodes in the combined file. Restarting reuses saved results. A batch with only some episodes saved is preserved and reported as incomplete.
