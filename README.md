# Improving Generalist Policies via Contrastive Flow at Test-Time

ContrastFlow is a training-free, test-time guidance method for flow-matching robot policies. This repository implements it for
two policy families and evaluates both on two simulation benchmarks, RoboLab-120 and LIBERO-PRO Swap:

- **π0.5**, a vision-language-action model: a PaliGemma vision-language tower with a flow-matching action expert.
- **Cosmos3**, a world action model: a DiT that jointly denoises future video frames and robot actions.

A generalist policy's text-to-vision attention already finds the image regions the instruction refers to, but its actions often
follow the behavior learned in the training scenes instead. ContrastFlow masks the most-attended visual tokens to get a second,
weaker prediction v− from the same frozen policy, and guides the flow with the contrast to the real prediction v+:

```
v = v+ + ω (v+ − v−)
```

It needs no training and no auxiliary models. The instruction is the same in both predictions, so ContrastFlow also composes with
the instruction classifier-free guidance that Cosmos3's sampler already applies.

With just a few lines of changes in the code, ContrastFlow substantially improves the visual grounding of these policies. 

**π0.5** (openpi's `sample_actions`)

```diff
 def sample_actions(self, device, observation, noise=None, num_steps=10):
     prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
-    _, past_key_values = self.paligemma_with_expert.forward(inputs_embeds=[prefix_embs, None], ...)
+    _, past_key_values, attn = self.paligemma_with_expert.forward(inputs_embeds=[prefix_embs, None], ..., output_attentions=True)
+    keep = select_evidence(attn, layer=12, rho=0.15)              # instruction -> image attention
+    _, past_key_values_neg = self.paligemma_with_expert.forward(inputs_embeds=[prefix_embs * keep, None], ...)
     x_t = noise
     while time >= -dt / 2:
         v_t = self.denoise_step(state, prefix_pad_masks, past_key_values, x_t, expanded_time)
+        v_neg = self.denoise_step(state, prefix_pad_masks, past_key_values_neg, x_t, expanded_time)  # evidence removed
+        v_t = v_t + omega * (v_t - v_neg)                         # ContrastFlow
         x_t = x_t + dt * v_t
         time += dt
     return x_t
```

**Cosmos3** (NVIDIA's `generate_samples_from_batch`)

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


## Results

Success rates (%) from Table 1 of the paper. Δ is the gain in percentage points over the same policy without ContrastFlow.

**RoboLab-120**: 120 unseen tasks, 10 episodes each, default instruction.

| Policy | Method | Simple | Moderate | Complex | Overall |
|---|---|---:|---:|---:|---:|
| π0.5-DROID | Base | 30.6 | 27.2 | 13.5 | 27.1 |
| | **ContrastFlow** | **35.5** | **34.4** | **25.3** | **33.7** |
| | Δ | +4.9 | +7.2 | +11.8 | +6.6 |
| Cosmos3-Nano-Policy-DROID | Base | 40.6 | 35.4 | 25.3 | 36.8 |
| | **ContrastFlow** | **45.5** | **36.7** | **32.9** | **40.8** |
| | Δ | +4.9 | +1.3 | +7.6 | +4.0 |

**LIBERO-PRO Swap**: objects swap positions, 4 suites × 10 tasks × 50 episodes.

| Policy | Method | Spatial | Object | Goal | Long | Overall |
|---|---|---:|---:|---:|---:|---:|
| π0.5-LIBERO | Base | 50.0 | 17.8 | 34.4 | 5.2 | 26.9 |
| | **ContrastFlow** | **56.0** | **24.0** | **40.6** | **11.8** | **33.1** |
| | Δ | +6.0 | +6.2 | +6.2 | +6.6 | +6.2 |
| Cosmos3-Nano-Policy-LIBERO-All-5K | Base | 41.0 | 12.4 | 19.6 | 3.4 | 19.1 |
| | **ContrastFlow** | **45.2** | **23.4** | **23.2** | **3.8** | **23.9** |
| | Δ | +4.2 | +11.0 | +3.6 | +0.4 | +4.8 |

The Cosmos3 base score on RoboLab-120 is NVIDIA's default-instruction result
([Cosmos3 technical report, Table 19](https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf#page=68)). The
Cosmos3 rows use NVIDIA's released sampler, which already applies classifier-free guidance to the instruction; ContrastFlow is
added on top of it.

## The two policies

Both implementations follow the same three steps: read the instruction's attention over the image tokens, mask the top-attended
tokens to form v−, and guide the flow with v+ + ω (v+ − v−). They differ where the two architectures differ.

| | π0.5 | Cosmos3 |
|---|---|---|
| Type | Vision-language-action model | World action model |
| Checkpoints | π0.5-DROID (joint position), π0.5-LIBERO (openpi) | Cosmos3-Nano-Policy-DROID, Cosmos3-Nano-Policy-LIBERO-All-5K |
| Attention | PaliGemma prefix, instruction → image tokens, layer 12, after an attention-sink filter | Reasoner, instruction → image tokens, layer 24, against a generic image-description prompt |
| Masked prediction v− | Input embeddings of the selected image tokens set to zero | Selected cells of the observed frame set to zero |
| What is guided | Action velocity | Video and action velocities |
| Sampler | 10 Euler steps, the first unguided | UniPC: 4 steps (RoboLab-120), 30 steps (LIBERO-PRO) |
| Code | [`contrastflow/guidance.py`](contrastflow/guidance.py), [`contrastflow/sinks.py`](contrastflow/sinks.py) | [`contrastflow/cosmos3/`](contrastflow/cosmos3) |
| Setup and running | [π0.5 guide](benchmarks/pi05/README.md) | [Cosmos3 guide](benchmarks/cosmos3/README.md) |

Settings used in the paper (ω = guidance strength, ρ = masking ratio):

| | RoboLab-120 | LIBERO-PRO Swap |
|---|---|---|
| π0.5 | ω = 1, ρ = 15 % of each camera (exterior and wrist) | ω = 2, ρ = 15 % of each camera (agent view and wrist) |
| Cosmos3 | ω = 1, ρ = 30 % of each of the three cameras | ω = 3, ρ = 5 % (wrist view while the gripper is open, agent view while holding) |

### π0.5

π0.5 runs from openpi's official checkpoints, converted to PyTorch, on unmodified upstream openpi. ContrastFlow ranks the image
tokens by the prompt's attention at PaliGemma layer 12, removes attention sinks with fixed per-camera masks
([`register_masks/`](register_masks)), and zeroes the input embeddings of the top 15 % of tokens in each camera. The
[π0.5 guide](benchmarks/pi05/README.md) covers installation, checkpoint conversion, the method step by step, and running and
scoring LIBERO-PRO; the [RoboLab-120 guide](benchmarks/robolab/README.md) covers its RoboLab policy server.

### Cosmos3

Cosmos3 runs from NVIDIA's released checkpoints in NVIDIA's Cosmos Framework, with ContrastFlow inside the policy server. The
instruction's attention comes from Reasoner layer 24 and is compared with the attention of a generic image-description prompt.
On RoboLab-120 the query is the full instruction. On LIBERO-PRO it is the object while the gripper is open and the destination
while it holds the object. ContrastFlow guides both the predicted video and the actions. The
[Cosmos3 guide](benchmarks/cosmos3/README.md) covers installation, checkpoints, the policy servers for both benchmarks, the
simulator clients and every guidance setting.


## Benchmarks

| Benchmark | Simulator setup | π0.5 | Cosmos3 |
|---|---|---|---|
| RoboLab-120 | [RoboLab-120 guide](benchmarks/robolab/README.md) (Isaac Sim 5.0) | [policy server](benchmarks/robolab/README.md#policy-server) | [policy server](benchmarks/cosmos3/README.md#policy-servers) |
| LIBERO-PRO Swap | [LIBERO-PRO guide](benchmarks/liberopro/README.md) (scenes bundled) | [run](benchmarks/pi05/README.md#running-libero-pro) | [run](benchmarks/cosmos3/README.md#simulator-clients) |

## Verification

- **π0.5.** On CPU, this code and the runtime behind the paper's numbers produce the same selected tokens, velocities and
  executed actions on all four LIBERO-PRO suites. On RoboLab-120, two synthetic observations with the same noise gave
  bit-identical action chunks. [Parity checks](docs/PARITY.md) · [LIBERO-PRO protocol and hardware](docs/PROVENANCE.md)
- **Cosmos3.** In a CPU comparison with the original RoboLab-120 implementation, two synthetic observations (one per gripper
  phase) produced identical camera masks, masked model inputs and guided velocities at all four solver steps.
  [Cosmos3 guide](benchmarks/cosmos3/README.md#guidance-settings)

For more on extracting, cleaning and using attention maps of multimodal models, see our
[AttWarp](https://github.com/dwipddalal/AttWarp) repository (attention-guided image warping for MLLMs, ICLR 2026).

## Repository layout

```
contrastflow/            π0.5: guidance.py (attention, evidence tokens, masked prefix, guided flow), sinks.py (sink filter),
                         policy.py (openpi loading, observation and action conversion), libero_env.py (LIBERO-PRO setup)
contrastflow/cosmos3/    Cosmos3: evidence.py (attention and evidence), masks.py (mask selection), guidance.py (velocity update)
benchmarks/pi05/         π0.5 guide
benchmarks/cosmos3/      Cosmos3 guide, policy servers, LIBERO-PRO runner and scorer
benchmarks/robolab/      RoboLab-120 guide, task list, π0.5 policy server, simulator runner and scorer for both policies
benchmarks/liberopro/    LIBERO-PRO Swap guide (simulator setup)
scripts/                 π0.5 LIBERO-PRO evaluation and scoring, cache builder
register_masks/          π0.5 attention-sink positions per benchmark and camera (from the paper runs)
third_party/             LIBERO-PRO swap scene files (MIT, from the official release)
env/                     exact package versions of the π0.5 LIBERO-PRO run
docs/                    PARITY.md, PROVENANCE.md
```

## Citation

```bibtex
@misc{dalal2026contrastflow,
  title  = {Improving Generalist Policies via Contrastive Flow at Test-Time},
  author = {Dalal, Dwip and Jain, Chahit and Potnis, Aditya and Pamichev, Paul and
            Chen, Yanlin and Jain, Unnat and Lazebnik, Svetlana},
  year   = {2026}
}
```

## Related work

The parallel LIBERO evaluation and the attention-map tools mentioned in the guides come from these papers:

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
