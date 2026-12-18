# Improving Generalist Policies via Contrastive Flow at Test-Time

[**📄&nbsp;Paper&nbsp;(PDF)**](https://arxiv.org/pdf/2612.27445) · [arXiv](https://arxiv.org/abs/2612.27445) · [🌐&nbsp;Project&nbsp;Page](https://contrastflow.github.io/) · [🎬&nbsp;Videos](https://contrastflow.github.io/#showcase) · [🔬&nbsp;Reproduce](#reproduce-the-results) · [BibTeX](#citation)

Dwip&nbsp;Dalal<sup>∗</sup>, Chahit&nbsp;Jain<sup>∗</sup>, Aditya&nbsp;Potnis, Paul&nbsp;Pamichev, Yanlin&nbsp;Chen, Svetlana&nbsp;Lazebnik<sup>†</sup>, Unnat&nbsp;Jain<sup>†</sup><br>
<sup>∗</sup> Equal contribution &nbsp; · &nbsp; <sup>†</sup> Equal advising

**ContrastFlow** uses a robot policy’s own attention to guide its actions at test time. We compare two predictions from the same policy, one with the full observation and one with the most attended visual tokens masked. Amplifying the difference steers the robot toward the target without further training or a second model.

<p align="center">
  <img src="assets/contrastflow-method.png" width="76%" alt="The robot sees a plate in a new position. Masking the plate shifts the predicted motion farther toward the old position. ContrastFlow uses the difference to steer the bowl toward the plate." />
</p>

On **RoboLab-120**, success rises from **27.1% to 33.7%** for π0.5 and from **36.8% to 40.8%** for Cosmos3. This repository contains the code for both policies on RoboLab-120 and LIBERO-PRO Swap. The [real-world experiments](#real-world-experiments) show how the same idea works on a physical robot.

## Contents

- [Motivation](#motivation) · [Method](#method) · [Policy implementations](#policy-implementations)
- [Simulation results](#simulation-results) · [Real-world experiments](#real-world-experiments)
- [Reproduce the results](#reproduce-the-results) · [Verification](#verification) · [Repository layout](#repository-layout)
- [Citation](#citation) · [Related work](#related-work) · [License](#license) · [Acknowledgements](#acknowledgements)

## Motivation

In this LIBERO-PRO task, the robot learns to place a black bowl on a plate. At test time, the plate and a metal ramekin swap positions. As the robot carries the bowl, π0.5’s attention follows the plate to its new location. Its gripper still moves to the old one.

<p align="center">
  <img src="assets/plate-swap.jpg" width="78%" alt="Training and test layouts above two rollouts. The base policy places the bowl at the old location, outlined in red. ContrastFlow reaches the relocated plate, outlined in green." />
</p>

In both rows, attention shifts from the bowl to the plate during transport. With ContrastFlow, the gripper follows that shift and places the bowl on the relocated plate.

## Method

1. **Locate the target.** Read the attention from the instruction to the image tokens. Rank the visual tokens by how strongly they respond to the instruction.
2. **Mask the evidence.** Keep the instruction fixed and mask the most attended visual tokens. The same frozen policy predicts a velocity with the original observation (`v`) and a second velocity with the masked observation (`v_masked`).
3. **Guide the motion.** Add the scaled difference to the original velocity at each guided step. The weight `ω` controls the strength of the correction.

```text
v_guided = v + ω (v − v_masked)
```

In the example above, hiding the plate pulls the prediction farther toward its training location. The difference points back toward the visible plate.

## Policy implementations

| | π0.5 | Cosmos3 |
|---|---|---|
| Policy | Vision-language-action model with a PaliGemma backbone and an action expert | World action model that jointly denoises video and actions |
| Attention | PaliGemma layer 12 with per-camera attention sinks filtered out | Reasoner layer 24, compared with a generic image-description prompt |
| Mask | Zero the selected image token embeddings | Zero selected latent cells in the observed frame |
| Guidance | Action velocity, after the first of 10 Euler steps | Video and action velocities alongside instruction guidance |
| Code | [Sampler](contrastflow/guidance.py) · [Sink filter](contrastflow/sinks.py) | [Attention](contrastflow/cosmos3/evidence.py) · [Masks](contrastflow/cosmos3/masks.py) · [Velocity update](contrastflow/cosmos3/guidance.py) |

The paper uses the following guidance strengths (`ω`) and masking ratios (`ρ`).

| Policy | RoboLab-120 | LIBERO-PRO Swap |
|---|---|---|
| π0.5 | ω = 1, ρ = 15% per camera (exterior and wrist) | ω = 2, ρ = 15% per camera (agent and wrist) |
| Cosmos3 | ω = 1, ρ = 30% per camera across three views | ω = 3, ρ = 5% of the wrist view while open or the agent view while holding |

<details>
<summary><strong>π0.5</strong> · How guidance changes the openpi sampler</summary>

The sketch below shows the LIBERO-PRO update. The sampler caches the original and masked prefixes once per action chunk. On [RoboLab-120](benchmarks/robolab/README.md#policy-server), it also rescales the masked velocity before taking the difference.

```diff
 def sample_actions(self, device, observation, noise=None, num_steps=10):
     prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
-    _, past_key_values = self.paligemma_with_expert.forward(inputs_embeds=[prefix_embs, None], ...)
+    _, past_key_values, attn = self.paligemma_with_expert.forward(inputs_embeds=[prefix_embs, None], ..., output_attentions=True)
+    keep = select_evidence(attn, layer=12, rho=0.15)              # instruction -> image attention
+    _, past_key_values_neg = self.paligemma_with_expert.forward(inputs_embeds=[prefix_embs * keep, None], ...)
     x_t = noise
     for step in range(num_steps):
         v_t = self.denoise_step(state, prefix_pad_masks, past_key_values, x_t, expanded_time)
+        if step > 0:
+            v_neg = self.denoise_step(state, prefix_pad_masks, past_key_values_neg, x_t, expanded_time)
+            v_t = v_t + omega * (v_t - v_neg)
         x_t = x_t + dt * v_t
         time += dt
     return x_t
```

[Full π0.5 implementation](contrastflow/guidance.py) · [Step-by-step guide](benchmarks/pi05/README.md#method)

</details>

<details>
<summary><strong>Cosmos3</strong> · How guidance combines with NVIDIA’s sampler</summary>

This sketch shows the RoboLab update. The sampler adds a visual correction to the velocity it already computes with classifier-free guidance on the instruction. The implementation smooths the action correction along each chunk.

```diff
 def generate_samples_from_batch(self, data_batch, guidance, num_steps, ...):
+    evidence = self.reasoner.observe(observation, ai_caption, task)  # instruction -> image attention, layer 24
+    mask = latent_mask(evidence.maps, ...)
     for timestep in sampler.timesteps:
         cond_v = self._get_velocity(noise_x=noise_x, text_tokens=cond_tokens, timestep=timestep, ...)
         uncond_v = self._get_velocity(noise_x=noise_x, text_tokens=uncond_tokens, timestep=timestep, ...)
         v_pred = uncond_v + guidance * (cond_v - uncond_v)          # instruction CFG, as released
+        masked_state = noise_x.masked_fill(mask, 0)                  # evidence removed
+        cf = self._get_velocity(noise_x=masked_state, text_tokens=cond_tokens, timestep=timestep, ...)
+        v_pred = v_pred + omega * (cond_v - cf)                      # ContrastFlow
         noise_x = sampler.step(v_pred, timestep, noise_x)
     return noise_x
```

RoboLab uses four UniPC steps and masks the current state at every step. LIBERO-PRO uses 30 steps and advances the masked prediction along its own trajectory. The attention query switches from the object to the destination once the gripper holds the object.

[Full Cosmos3 implementation](contrastflow/cosmos3/guidance.py) · [Guidance settings](benchmarks/cosmos3/README.md#guidance-settings)

</details>

## Simulation results

[Table 1 of the paper](https://arxiv.org/pdf/2612.27445#page=4) reports task success rates in percent. Δ is the change in percentage points over the corresponding base policy.

### RoboLab-120

[Watch the rollouts](https://contrastflow.github.io/#robolab) · 120 unseen tasks × 10 episodes per task, using the default instruction.

| Policy | Method | Simple | Moderate | Complex | Overall |
|---|---|---:|---:|---:|---:|
| π0.5-DROID | Base | 30.6 | 27.2 | 13.5 | 27.1 |
| | **ContrastFlow** | **35.5** | **34.4** | **25.3** | **33.7** |
| | Δ | +4.9 | +7.2 | +11.8 | +6.6 |
| Cosmos3-Nano-Policy-DROID | Base | 40.6 | 35.4 | 25.3 | 36.8 |
| | **ContrastFlow** | **45.5** | **36.7** | **32.9** | **40.8** |
| | Δ | +4.9 | +1.3 | +7.6 | +4.0 |

The Cosmos3 baseline comes from [NVIDIA’s technical report, Table 19](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf#page=68).

### LIBERO-PRO Swap

[Watch the rollouts](https://contrastflow.github.io/#libero-pro) · 4 suites × 10 tasks × 50 initial states. Objects swap positions while the instruction stays fixed.

| Policy | Method | Spatial | Object | Goal | Long | Overall |
|---|---|---:|---:|---:|---:|---:|
| π0.5-LIBERO | Base | 50.0 | 17.8 | 34.4 | 5.2 | 26.9 |
| | **ContrastFlow** | **56.0** | **24.0** | **40.6** | **11.8** | **33.1** |
| | Δ | +6.0 | +6.2 | +6.2 | +6.6 | +6.2 |
| Cosmos3-Nano-Policy-LIBERO-All-5K | Base | 41.0 | 12.4 | 19.6 | 3.4 | 19.1 |
| | **ContrastFlow** | **45.2** | **23.4** | **23.2** | **3.8** | **23.9** |
| | Δ | +4.2 | +11.0 | +3.6 | +0.4 | +4.8 |

## Real-world experiments

On a UFactory xArm7, small errors can leave a cable outside its slot or a test tube resting on the rim of the rotor. The bottom row compares the final alignment of the base policy (red) and ContrastFlow (green).

<p align="center">
  <img src="assets/real-world-tasks.jpg" width="100%" alt="An xArm7 inserts a cable, relocates a power adapter, loads a centrifuge, and stops a titration at a marked level. Close-ups compare each final position." />
</p>

Each task links to a side-by-side video. The table shows overall success rates (%) ± binomial standard error from [Table 5](https://arxiv.org/pdf/2612.27445#page=8).

| Task | Base π0.5 | π0.5 with ContrastFlow |
|---|---:|---:|
| [Cable insertion](https://contrastflow.github.io/#rw-eval-cable) | 25.0 ± 4.8 | **75.0 ± 4.8** |
| [Adapter relocation](https://contrastflow.github.io/#rw-eval-adapter) | 20.0 ± 6.3 | **62.5 ± 7.7** |
| [Centrifuge loading](https://contrastflow.github.io/#rw-eval-centrifuge) | 25.0 ± 6.8 | **60.0 ± 7.7** |
| [Titration](https://contrastflow.github.io/#rw-eval-burette) | 11.7 ± 4.1 | **50.0 ± 6.5** |

[Table 6](https://arxiv.org/pdf/2612.27445#page=8) also covers cable insertion and adapter relocation with Qwen-GR00T, Cosmos3-Edge, Anchor-Align, and MolmoAct2.

## Reproduce the results

```bash
git clone https://github.com/dwipddalal/ContrastFlow.git
cd ContrastFlow
export CF_ROOT="$PWD"
```

### Installation and checkpoints

- **π0.5** · [Install openpi](benchmarks/pi05/README.md#install-openpi) with Python 3.11. Convert the official [π0.5-LIBERO](benchmarks/pi05/README.md#checkpoints) or [π0.5-DROID joint-position](benchmarks/robolab/README.md#policy-server) checkpoint to PyTorch. The conversion guide includes the normalization statistics.
- **Cosmos3** · [Install the Cosmos Framework and download the weights](benchmarks/cosmos3/README.md#policy-servers). Select DROID for RoboLab or LIBERO-All-5K for LIBERO-PRO. The LIBERO checkpoint requires Hugging Face access approval.

### Evaluation

Choose a benchmark, set up its simulator, then follow the instructions for your policy. RoboLab runs the policy server and simulator in separate environments.

| Benchmark | Simulator setup | π0.5 | Cosmos3 |
|---|---|---|---|
| RoboLab-120 | [Isaac Sim 5.0 and RoboLab](benchmarks/robolab/README.md#simulator) | [Policy server](benchmarks/robolab/README.md#policy-server) · [Runner and scorer](benchmarks/robolab/README.md#simulator) | [Policy server](benchmarks/cosmos3/README.md#policy-servers) · [Client and scorer](benchmarks/cosmos3/README.md#simulator-clients) |
| LIBERO-PRO Swap | [Simulator and bundled scenes](benchmarks/liberopro/README.md#simulator-setup) | [Run and score](benchmarks/pi05/README.md#running-libero-pro) | [Policy server](benchmarks/cosmos3/README.md#policy-servers) · [Client and scorer](benchmarks/cosmos3/README.md#simulator-clients) |

### Example with π0.5 on LIBERO-PRO Swap

After setting up openpi and LIBERO-PRO, set `CKPT` to the converted π0.5-LIBERO checkpoint directory. The [paper script](scripts/run_paper.sh) runs all four suites using the original [task groups](scripts/paper_groups.txt). Each group starts a separate process because the noise sequence depends on task order.

```bash
cd "$CF_ROOT"
CKPT="$CKPT" OUT=runs/contrastflow OMEGA=2 bash scripts/run_paper.sh
python scripts/score.py --run runs/contrastflow
```

If you already have results, run only the scoring command. To compare with saved baseline episodes, add `--ref /path/to/baseline`. Resuming skips completed trials, but the remaining trials can receive a different noise sequence.

## Verification

- **π0.5** · [CPU parity checks](docs/PARITY.md) matched the original runtime’s selected tokens, velocities, and executed actions on all four LIBERO-PRO suites. On RoboLab, two synthetic observations with identical noise produced bit-identical action chunks.
- **Cosmos3** · [RoboLab CPU checks](benchmarks/cosmos3/README.md#guidance-settings) matched the original camera masks, masked model inputs, and guided velocities at all four solver steps for two synthetic observations, one per gripper phase.

## Repository layout

| Path | Contents |
|---|---|
| [`contrastflow/`](contrastflow/) | π0.5 sampler, attention filtering, openpi wrapper, and LIBERO environment |
| [`contrastflow/cosmos3/`](contrastflow/cosmos3/) | Cosmos3 attention, mask selection, and velocity updates |
| [`benchmarks/pi05/`](benchmarks/pi05/README.md) | π0.5 installation, checkpoints, and evaluation guide |
| [`benchmarks/cosmos3/`](benchmarks/cosmos3/README.md) | Cosmos3 policy servers, LIBERO-PRO client, and scorer |
| [`benchmarks/robolab/`](benchmarks/robolab/README.md) | Task list, π0.5 server, simulator clients, and scorer for both policies |
| [`benchmarks/liberopro/`](benchmarks/liberopro/README.md) | LIBERO-PRO simulator setup |
| [`scripts/`](scripts/) | π0.5 LIBERO-PRO evaluation, scoring, and cache builder |
| [`register_masks/`](register_masks/) | Fixed attention-sink positions for each benchmark and camera |
| [`third_party/liberopro_swap/`](third_party/liberopro_swap/) | Bundled LIBERO-PRO swap scenes and initial states |
| [`env/requirements-freeze.txt`](env/requirements-freeze.txt) | Pinned packages for the π0.5 LIBERO-PRO run |
| [`docs/PARITY.md`](docs/PARITY.md) | Checks against the original π0.5 runtime |

## Citation

```bibtex
@misc{dalal2026improvinggeneralistpoliciescontrastive,
  title={Improving Generalist Policies via Contrastive Flow at Test-Time},
  author={Dwip Dalal and Chahit Jain and Aditya Potnis and Paul Pamichev and
          Yanlin Chen and Svetlana Lazebnik and Unnat Jain},
  year={2026},
  eprint={2612.27445},
  archivePrefix={arXiv},
  primaryClass={cs.RO},
  url={https://arxiv.org/abs/2612.27445},
}
```

## Related work

For batched LIBERO evaluation, see [Anchor-Align](https://github.com/dwipddalal/Anchor-Align). For more on working with attention maps, see [AttWarp](https://github.com/dwipddalal/AttWarp).

```bibtex
@article{dalal2026anchoralign,
  title   = {Generalizable VLA Finetuning via Representation Anchoring and Language-Action Alignment},
  author  = {Dalal, Dwip and Patel, Shivansh and Jain, Chahit and Kim, Jeonghwan and Mishra, Utkarsh and Song, Yuchen and Ha, Hyeonjeong and Baratian, Alex and Ji, Heng and Lazebnik, Svetlana and Jain, Unnat},
  journal = {arXiv preprint arXiv:2607.13429},
  year    = {2026}
}

@inproceedings{dalal2026constructive,
  title     = {Constructive Distortion: Improving {MLLMs} with Attention-Guided Image Warping},
  author    = {Dalal, Dwip and Vashishtha, Gautam and Mishra, Utkarsh and Kim, Jeonghwan and Kanda, Madhav and Ha, Hyeonjeong and Lazebnik, Svetlana and Ji, Heng and Jain, Unnat},
  booktitle = {International Conference on Learning Representations (ICLR)},
  pages     = {23639--23672},
  year      = {2026},
  url       = {https://proceedings.iclr.cc/paper_files/paper/2026/file/288b63aa98084366c4536ba0574a0f22-Paper-Conference.pdf}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE). The LIBERO-PRO scene files in `third_party/` keep
their own MIT license. The π0.5 and Cosmos3 weights (not included) are subject to their own terms.

## Acknowledgements

This code builds on [openpi](https://github.com/Physical-Intelligence/openpi) (π0.5 model and weights), NVIDIA's
[Cosmos Framework](https://github.com/NVIDIA/cosmos-framework) (Cosmos3 model and weights),
[RoboLab](https://github.com/NVlabs/RoboLab), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and
[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO).
