"""Visual guidance for Cosmos3 video and action generation."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .masks import latent_mask


def _smooth_term(term: torch.Tensor, c: torch.Tensor, shape: tuple[int, ...], sigma: float) -> torch.Tensor:
    """Gaussian smoothing (sigma steps) of the action-block term along the chunk, over the rows whose cond velocity
    is not identically zero (the noisy action rows; conditioned rows have zero velocity), replicate ends."""
    T = int(shape[0])
    D = term.numel() // T
    x = term.view(T, D)
    live = torch.nonzero(c.view(T, D).abs().sum(1) > 0).flatten()
    if live.numel() < 2:
        return term
    r = max(1, math.ceil(3 * sigma))
    ker = torch.exp(
        -(torch.arange(-r, r + 1, device=term.device, dtype=term.dtype) ** 2) / (2 * sigma * sigma)
    )
    ker = ker / ker.sum()
    seg = x.index_select(0, live).t()[None]  # [1, D, n]
    seg = F.pad(seg, (r, r), mode="replicate")
    sm = F.conv1d(seg, ker.view(1, 1, -1).expand(D, 1, -1).contiguous(), groups=D)[0].t()  # [n, D]
    out = x.clone()
    out[live] = sm
    return out.reshape(-1)


def velocity_builder(evidence, *, libero):
    """Build a request-local postprocessor for generate_samples_from_batch."""
    omega = 3.0 if libero else 1.0

    def build(*, model, net, cond_tokens, sequence_plans, gen_data_clean):
        from cosmos_framework.model.generator.diffusion.samplers.fm_solvers_unipc import (
            FlowUniPCMultistepScheduler,
        )
        from cosmos_framework.model.generator.omni_mot_model import VelocityPostprocess

        vision = gen_data_clean.x0_tokens_vision
        actions = gen_data_clean.x0_tokens_action
        masks, solvers = [], []
        for frame, ev in zip(vision, evidence, strict=True):
            mask = latent_mask(ev.maps, *frame.shape[-2:], frame.device, libero=libero, holding=ev.holding)
            masks.append(mask)
            if not libero:
                continue
            cfg = model.sampler.cfg
            solver = FlowUniPCMultistepScheduler(
                num_train_timesteps=cfg.num_train_timesteps,
                shift=cfg.shift,
                use_dynamic_shifting=cfg.use_dynamic_shifting,
            )
            solver.set_timesteps(30, device=frame.device, shift=5.0)
            solvers.append(solver)
        libero_state = []
        k = 0

        def apply(velocity, noise_x, timestep, text_guidance_scale):
            nonlocal k, libero_state
            if libero and int(timestep.flatten()[0]) != int(solvers[0].timesteps[k]):
                raise ValueError("Counterfactual and policy schedules differ")
            # RoboLab masks a fresh copy of the current noisy state at every step.
            # LIBERO starts the masked branch from the same noise draw as the policy (the same noisy video and
            # action chunk, with the attended cells erased), then advances it with its own UniPC steps.
            masked_state = libero_state
            if not libero or k == 0:
                masked_state = []
                for x, frame, act, mask in zip(noise_x, vision, actions, masks, strict=True):
                    if x.numel() != frame.numel() + act.numel():
                        raise ValueError("Expected a flattened video and action sequence")
                    copy = x.clone()
                    copy[: frame.numel()].view_as(frame)[:, :, 0, ...][..., mask] = 0
                    masked_state.append(copy)
            cf = model._get_velocity(
                noise_x=masked_state,
                text_tokens=cond_tokens,
                skip_text_tokens=False,
                net=net,
                timestep=timestep,
                sequence_plans=sequence_plans,
                gen_data_clean=gen_data_clean,
                packed_sequence_template=None,
                memory=None,
                has_noisy_actions=True,
            )
            if libero:
                libero_state = [
                    s.step(model_output=v, timestep=s.timesteps[k], sample=x.unsqueeze(0), return_dict=False)[
                        0
                    ].squeeze(0)
                    for s, v, x in zip(solvers, cf, masked_state, strict=True)
                ]
            modified = []
            for c, m, frame, act, ev in zip(velocity, cf, vision, actions, evidence, strict=True):
                if libero and (not ev.active or (not ev.holding and k >= 22)):
                    modified.append(c)
                    continue
                n = frame.numel()
                c = c.float()
                delta = c - m.float()
                delta[n:] = _smooth_term(delta[n:], c[n:], act.shape, 4.0)
                out = c + (omega / text_guidance_scale) * delta
                if libero:
                    out[n:].view_as(act)[:, 9] = c[n:].view_as(act)[:, 9]
                modified.append(out)
            k += 1
            return modified

        branch = "ceg_cf_cond" if libero else "ceg"
        return VelocityPostprocess(apply=apply, cfg_branches=lambda timestep: (branch,))

    return build
