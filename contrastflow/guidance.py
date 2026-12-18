"""ContrastFlow: training-free contrastive guidance for the pi0.5 flow-matching action expert.

At every policy call (one action chunk), with the observation o = (agent image, wrist image, prompt):

  1. Attention. Run the PaliGemma prefix once and read the prompt-token -> image-token attention
     at LLM layer `layer` (12; averaged over the 8 heads and over the natural-language prompt tokens).
  2. Evidence tokens T. Per camera (agent view AND wrist view), clean the 16 x 16 map of
     attention sinks (sinks.py), smooth it with a 5 x 5 box filter and keep the top `rho` (15 %)
     tokens.
  3. Counterfactual prefix. Encode the prefix a second time with the INPUT embeddings of T set to
     zero (pad mask and positions unchanged): the same scene with the attended evidence deleted.
  4. Guided flow. Integrate the action flow from noise with 10 Euler steps (t = 1 -> 0). At each step
       v+ = v(x_t, t | real prefix),   v- = v(x_t, t | counterfactual prefix),
       v  = v+ + omega * (v+ - v-)                  (omega = 2, the same on all 32 action dims,
                                                     gripper and zero-padded dims included)
     The first `zero_init_k` (1) step uses the factual velocity (v = v+).

This is the computation of the frozen runtime that produced the paper's LIBERO-PRO row
(cf_steer_batched.py, md5 7690e427..., run with --m18_mode emb_zero --attn_source language
--guidance cfg --cfg_zero --s_fixed 1 --cf_wrist --aw '{"mode": "const", "omega": 2.0}') with
everything else removed; on CPU its selected tokens, v+, v-, action chunks and executed actions
were checked to be bit-identical to that runtime. The torch RNG is used exactly as there: two noise
draws per call; the first fed the runtime's unguided fallback sample (never used: 0 fallbacks in
2,000 episodes) and is drawn and discarded here, the second is the initial noise of the guided flow.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks

from contrastflow.sinks import clean_map

# PaliGemma token ids that are never attention queries
NEWLINE_ID = 108                       # "\n" that ends the pi0.5 prompt
STATE_ID, COLON_ID, SEMICOLON_ID = 3040, 235292, 235289   # "State", ":", ";" (only in prompts with a discretised state)


# ── 1. prefix encoding (real or counterfactual) ───────────────────────────────

@torch.no_grad()
def encode_prefix(model, observation, zero_keep=None, output_attentions=False):
    """Run the PaliGemma prefix (SigLIP images + prompt) and return its KV cache.

    zero_keep: optional [B, P] bool; False = set that token's input embedding to zero (the
      counterfactual prefix). Pad mask and RoPE positions are left unchanged.
    Returns (pad_masks [B, P], kv_cache, state, layout, attn) where attn is the stacked
    self-attention [L, B, H, P, P] when output_attentions, else None."""
    images, img_masks, lang_tokens, lang_masks, state = model._preprocess_observation(observation, train=False)
    embs, pad_masks, att_masks = model.embed_prefix(images, img_masks, lang_tokens, lang_masks)
    if zero_keep is not None:
        embs = embs.clone()
        embs[~zero_keep.to(embs.device).bool()] = 0.0
    att_4d = model._prepare_attention_masks_4d(make_att_2d_masks(pad_masks, att_masks))
    position_ids = torch.cumsum(pad_masks, dim=1) - 1
    lm = model.paligemma_with_expert.paligemma.language_model
    lm.config._attn_implementation = "eager"
    out = lm.forward(inputs_embeds=embs, attention_mask=att_4d, position_ids=position_ids,
                     past_key_values=None, use_cache=True, adarms_cond=None,
                     output_attentions=output_attentions)
    # token layout: the images first (equal spans), then the prompt
    n_img, P, n_lang = len(images), pad_masks.shape[1], lang_tokens.shape[1]
    per = (P - n_lang) // n_img
    layout = {"image_spans": [(i * per, (i + 1) * per) for i in range(n_img)], "lang_span": (n_img * per, P)}
    attn = torch.stack(list(out.attentions), dim=0) if output_attentions else None
    return pad_masks, out.past_key_values, state, layout, attn


# ── 2. evidence-token selection ───────────────────────────────────────────────

def prompt_query_positions(token_ids, token_mask, lang_start, lang_end):
    """Prefix positions of the natural-language prompt tokens (no BOS / padding / newline and, if the
    prompt carries a discretised state, none of its digits)."""
    ids = [int(t) for t in token_ids]
    state = set()
    if STATE_ID in ids:
        a = ids.index(STATE_ID) + 1
        a += int(a < len(ids) and ids[a] == COLON_ID)
        if SEMICOLON_ID in ids[a:]:
            state = {lang_start + i for i in range(a, ids.index(SEMICOLON_ID, a))}
    out = []
    for j in range(lang_end - lang_start):
        if j >= len(ids) or not bool(token_mask[j]):
            continue
        p = lang_start + j
        if p in state or ids[j] <= 2 or ids[j] == NEWLINE_ID:
            continue
        out.append(p)
    return out


def top_fraction_mask(attn_2d: np.ndarray, rho: float, smooth_k: int = 5) -> np.ndarray:
    """[gh, gw] uint8: 1 where the box-smoothed map is at or above its (1 - rho) quantile."""
    a = torch.from_numpy(np.asarray(attn_2d, dtype=np.float32))[None, None]
    a = F.avg_pool2d(a, kernel_size=smooth_k, stride=1, padding=smooth_k // 2)[0, 0]
    thr = torch.quantile(a, round(1.0 - rho, 12)).item()     # rho 0.15 -> quantile 0.85
    return (a >= thr).numpy().astype(np.uint8)


def select_evidence(prefix_attn, j, query, layout, register_masks, layer=12, rho=0.15, cameras=(0, 1),
                    ratio_thresh=2.0, iters=15, sigma=0.8):
    """Keep mask over the prefix of env j (False = evidence token to delete) and the cleaned maps.

    prefix_attn: [L, B, H, P, P] prefix self-attention. The map of a camera is the attention of the
    prompt tokens `query` to that camera's tokens at `layer`, averaged over heads and prompt tokens."""
    per_layer = prefix_attn[:, j][:, :, query, :].float().mean(dim=(1, 2)).cpu()    # [L, P]
    P = int(layout["lang_span"][1])
    keep = torch.ones(P, dtype=torch.bool)
    maps = {}
    for cam in cameras:
        s, e = layout["image_spans"][cam]
        clean = clean_map(per_layer[layer, s:e], register_masks[cam], ratio_thresh, iters, sigma)
        clean = clean.cpu().numpy().astype(np.float32)
        mask = top_fraction_mask(clean, rho)
        rows, cols = np.nonzero(mask)
        keep[[s + int(r) * clean.shape[1] + int(c) for r, c in zip(rows, cols)]] = False
        maps[cam] = clean
    return keep, maps


# ── 3. guided flow ────────────────────────────────────────────────────────────

@torch.no_grad()
def guided_flow(model, state, pad_pos, kv_pos, pad_neg, kv_neg, noise, num_steps=10, omega=2.0, zero_init_k=1,
                record=None, project_negative=False):
    """Integrate the guided velocity from t = 1 to 0. The first zero_init_k steps use v+ only.
    With project_negative, fit the magnitude of v- to v+ before taking their difference.
    An optional record list receives (step, v+, v-) with v- set to None on unguided steps."""
    if omega == 0 or zero_init_k >= num_steps:
        raise ValueError("ContrastFlow requires a nonzero guidance weight and at least one guided step")
    device = noise.device
    B = noise.shape[0]
    dt = torch.tensor(-1.0 / num_steps, dtype=torch.float32, device=device)
    t = torch.tensor(1.0, dtype=torch.float32, device=device)
    x, step = noise, 0
    while t >= -dt / 2:
        et = t.expand(B)
        v_pos = model.denoise_step(state, pad_pos, kv_pos, x, et)
        v_neg = None
        if step >= zero_init_k:
            v_neg = model.denoise_step(state, pad_neg, kv_neg, x, et)
            negative = v_neg
            if project_negative:
                # RoboLab fits one coefficient per observation over the full action chunk.
                positive_flat = v_pos.flatten(1)
                negative_flat = v_neg.flatten(1)
                dot = (positive_flat * negative_flat).sum(dim=1)
                norm_sq = negative_flat.square().sum(dim=1).clamp_min(1e-8)
                negative = (dot / norm_sq)[:, None, None] * v_neg
            v = v_pos + omega * (v_pos - negative)
        else:
            v = v_pos
        if record is not None:
            record.append((step, v_pos, v_neg))
        x = x + dt * v
        t = t + dt
        step += 1
    return x


class ContrastFlow:
    """One policy call for a batch of envs: observations -> guided action chunks (normalised units).

    omega: contrastive guidance weight. rho: fraction of each camera's tokens deleted.
    layer: LLM layer whose prompt -> image attention selects the tokens. cameras: (0, 1) = agent
    view and wrist view. num_steps / zero_init_k: Euler steps / unguided first steps."""

    def __init__(self, model, register_masks, omega=2.0, rho=0.15, layer=12, cameras=(0, 1),
                 num_steps=10, zero_init_k=1, project_negative=False):
        self.model, self.register_masks = model, register_masks
        self.omega, self.rho, self.layer, self.cameras = float(omega), float(rho), int(layer), tuple(cameras)
        self.num_steps, self.zero_init_k = int(num_steps), int(zero_init_k)
        self.project_negative = project_negative
        self.last = {}                                   # inspection: keep mask, maps, per-step velocities

    @torch.no_grad()
    def sample(self, observation, device, record=False):
        model = self.model
        B = observation.state.shape[0]
        shape = (B, model.config.action_horizon, model.config.action_dim)
        # RNG parity with the paper runtime: draw 1 fed its unguided fallback sample (discarded),
        # draw 2 is the initial noise of the guided flow.
        model.sample_noise(shape, device)
        noise = model.sample_noise(shape, device)
        pad_pos, kv_pos, state, layout, attn = encode_prefix(model, observation, output_attentions=True)
        lang_start, lang_end = layout["lang_span"]
        rows, maps = [], []
        for j in range(B):
            q = prompt_query_positions(observation.tokenized_prompt[j].tolist(),
                                       observation.tokenized_prompt_mask[j].tolist(), lang_start, lang_end)
            if not q:
                raise ValueError(f"env {j}: the prompt has no language tokens to query attention with")
            k, m = select_evidence(attn, j, q, layout, self.register_masks, self.layer, self.rho, self.cameras)
            rows.append(k)
            maps.append(m)
        del attn
        keep = torch.stack(rows).to(device)
        pad_neg, kv_neg, _, _, _ = encode_prefix(model, observation, zero_keep=keep)
        steps = [] if record else None
        x = guided_flow(model, state, pad_pos, kv_pos, pad_neg, kv_neg, noise, self.num_steps, self.omega,
                        self.zero_init_k, record=steps, project_negative=self.project_negative)
        if record:
            self.last = {"keep": keep.cpu(), "maps": maps, "steps": steps,
                         "noise": noise, "x": x, "layout": layout}
        return x
