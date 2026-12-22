# Cosmos3

ContrastFlow uses the Cosmos3 DROID policy on RoboLab-120 and the LIBERO-All-5K policy on the four LIBERO-PRO Swap suites.

## Main paper results

Table 1 reports success rates by LIBERO-PRO suite and RoboLab task difficulty.

| LIBERO-PRO Swap | Spatial | Object | Goal | Long | Overall |
|---|---:|---:|---:|---:|---:|
| Base Cosmos3 | 41.0% | 12.4% | 19.6% | 3.4% | 19.1% |
| ContrastFlow | 45.2% | 23.4% | 23.2% | 3.8% | 23.9% |

Each suite has ten tasks and fifty initial states per task.

| RoboLab-120 | Simple | Moderate | Complex | Overall |
|---|---:|---:|---:|---:|
| Base Cosmos3, NVIDIA Table 19 | 40.6% | 35.4% | 25.3% | 36.8% |
| ContrastFlow | 45.5% | 36.7% | 32.9% | 40.8% |

RoboLab-120 uses the default instruction for ten episodes on each of its 120 tasks. NVIDIA reports the base policy’s success rates. [NVIDIA technical report, Table 19](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf#page=68)

## Policy servers

Install NVIDIA's Cosmos Framework at revision `cf5d68c00d97ccd2480a2320ed652b92dec63102` in a CUDA environment, including its `policy-server` extra for RoboLab WebSocket requests. Use the activated framework environment for the server commands below. [Framework setup](https://github.com/NVIDIA/cosmos-framework/blob/cf5d68c00d97ccd2480a2320ed652b92dec63102/docs/setup.md)

Download the checkpoint for the intended benchmark. The LIBERO checkpoint requires Hugging Face access approval and an authenticated download. [DROID checkpoint](https://huggingface.co/nvidia/Cosmos3-Nano-Policy-DROID) · [LIBERO-All-5K checkpoint](https://huggingface.co/fwd4xl/cosmos3-nano-policy-liberoall-5k)

```bash
hf download nvidia/Cosmos3-Nano-Policy-DROID --revision 805c0d6d46196ecdc789213a6de72303c383895b --local-dir checkpoints/cosmos3-droid
hf download fwd4xl/cosmos3-nano-policy-liberoall-5k --revision 64798337c642c53f9e22332554ae92f76a86cf04 --local-dir checkpoints/cosmos3-libero
```

From the ContrastFlow root, start the guided policy server for the benchmark you want to run. Use `--host` and `--port` to configure the connection.

```bash
python -m benchmarks.cosmos3.serve robolab --checkpoint checkpoints/cosmos3-droid
python -m benchmarks.cosmos3.serve liberopro --checkpoint checkpoints/cosmos3-libero
```

## Simulator clients

Use the Isaac Sim and RoboLab checkout from the RoboLab setup guide. In that environment, `CF_ROOT` points to the ContrastFlow checkout. The Cosmos3 client sends the three RGB views and requests 32 joint-position actions per replan. Each environment has its own noise seed based on the task name, episode and chunk number. [RoboLab setup](../robolab/README.md)

```bash
PYTHONPATH="$PWD" .venv/bin/python "$CF_ROOT/benchmarks/robolab/run.py" --model cosmos3 --output "$PWD/output/cosmos3-robolab"
python "$CF_ROOT/benchmarks/robolab/score.py" --run "$PWD/output/cosmos3-robolab"
```

On every RoboLab step, the client checks each robot’s seven arm joints and gripper position. If any value is nonfinite or its absolute value exceeds 1,000, the client stops sending that robot to the policy for the rest of the episode. The robot repeats its last valid action, or receives zeros if it had no previous action. The other robots continue normally.

The runner reads each task’s batch sizes from the task list and includes the batch offset when calculating each episode’s noise seed. For 103 tasks it runs a batch of two followed by a batch of eight. For the other 17 tasks it runs five batches of two. It collects all ten episode slots per task in a single benchmark result file. [Task list](../robolab/tasks.csv)

For LIBERO, install LIBERO-PRO and its simulator dependencies and run the client from the ContrastFlow root. The client uses the bundled swap scenes, rotates both camera images by 180 degrees, waits ten settling steps and executes sixteen actions per replan. It converts the predicted 6D rotation to a rotation vector and thresholds the gripper command. Each suite has its own result file. Completed trials are reused when the command resumes. [LIBERO-PRO setup](../liberopro/README.md) · [Bundled swap scenes](../../third_party/liberopro_swap/README.md)

```bash
python -m benchmarks.cosmos3.run_liberopro --suite libero_spatial_swap --output runs/cosmos3-libero
python benchmarks/cosmos3/score.py --run runs/cosmos3-libero
```

The other suite names are `libero_object_swap`, `libero_goal_swap` and `libero_10_swap`. The HTTP server also accepts a single item at `/predict` or a list under `items` at `/predict_batch`. The client adapter builds the image, augmented prompt, bare task instruction and two Panda finger positions for each item. [LIBERO adapter](libero_client.py)

## Guidance settings

Both policies compare causal text-to-image attention in Reasoner layer 24 against a generic image-description prompt. They guide the video and action velocities and smooth the action difference along the chunk with a Gaussian of standard deviation four action steps. On RoboLab, each solver step starts the masked prediction from a fresh copy of the current state. Only the selected cells in the observed video frame are zeroed. Future video frames and action rows come from that same step. On LIBERO-PRO, the first frame is masked once and the copy advances along its own UniPC trajectory.

| Setting | RoboLab-120 | LIBERO-PRO Swap |
|---|---|---|
| Query | Full instruction | Object while open, destination while holding |
| Mask | 30% in each camera (66 wrist tokens, 18 tokens in each exterior view) | 5% of wrist latent cells while open, 5% of agent-view cells while holding |
| Guidance weight in the released sampler | 1 | 3 |
| UniPC steps, shift, text guidance | 4, 5, 3 | 30, 5, 1 |
| Active guidance | All four steps, in both gripper phases | First 22 steps while open, all steps while holding with a destination |

In a CPU comparison with the original RoboLab implementation, two synthetic observations (one per gripper phase) produced identical camera masks, masked model inputs and guided velocities at all four solver steps.

LIBERO compares the active phrase against both the generic caption and the other phrase when available, applies a 3 × 3 morphological opening, and preserves the factual gripper velocity. [Attention and evidence](../../contrastflow/cosmos3/evidence.py) · [Mask selection](../../contrastflow/cosmos3/masks.py) · [Velocity update](../../contrastflow/cosmos3/guidance.py)
