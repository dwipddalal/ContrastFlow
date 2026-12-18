"""Attention-sink ("register") cleaning of a camera's 16 x 16 attention map.

A few patch positions of a camera receive large attention whatever the image shows
(attention sinks). If they are not removed, the top-rho selection picks them instead of
the objects. Cleaning is done in three steps, exactly as in the paper run:

  1. register positions: positions that spike (more than 3x their 8-neighbour mean) in at
     least half of a set of reference attention maps are zeroed, and the map is rescaled
     to its original total;
  2. residual spikes: positions above 2x their neighbour mean are replaced by that mean
     (up to 15 rounds, stopping when no position is above 3x its neighbour mean);
  3. a 3 x 3 Gaussian blur (sigma 0.8).

The register positions come from a cache of reference attention maps (see
scripts/build_register_cache.py). Only two boolean 16 x 16 masks are kept from it.
Every operation below keeps the order and dtype of the original code, so the cleaned
maps are bit-identical to it.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _grid(n: int) -> tuple[int, int] | None:
    s = int(round(n ** 0.5))
    return (s, s) if s * s == n else None


def _neighbour_mean(h: torch.Tensor) -> torch.Tensor:
    """Mean of the 8 neighbours of every cell (zero padding, divided by the number of neighbours)."""
    k = torch.tensor([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]], dtype=h.dtype, device=h.device).view(1, 1, 3, 3)
    gh, gw = h.shape
    count = F.conv2d(torch.ones_like(h).view(1, 1, gh, gw), k, padding=1)[0, 0]
    total = F.conv2d(h.view(1, 1, gh, gw), k, padding=1)[0, 0]
    return total / count.clamp_min(1.0)


# ── register masks from a cache of reference attention maps ──────────────────

def register_masks_from_entries(entries, ratio: float = 3.0, min_frac: float = 0.5) -> dict[int, torch.Tensor]:
    """{camera index: [16, 16] bool} register positions.

    entries: the cache written by scripts/build_register_cache.py, a list of dicts with
      "layout"["image_spans"] and "denoise_attn" = [1, L, 1, H, Q, P] prompt-token -> prefix
      attention of one frame. Every (frame, layer) gives one sample (mean over heads and
      prompt tokens); a position is a register if it spikes in >= min_frac of the samples."""
    masks = {}
    for cam in (0, 1):
        freq, total = None, 0
        for e in entries:
            s, t = e["layout"]["image_spans"][cam]
            grid = _grid(t - s)
            if grid is None:
                continue
            attn = e["denoise_attn"]
            for li in range(attn.shape[1]):
                heat = attn[:, li, 0].float()[..., s:t].mean(dim=(0, 1, 2))
                h = heat.reshape(grid).float()
                nm = _neighbour_mean(h).clamp_min(1e-12)
                m = (h > ratio * nm).float()
                freq = torch.zeros_like(h) if freq is None else freq
                freq += m
                total += 1
        masks[cam] = (freq / max(total, 1)) >= min_frac
    return masks


def load_register_masks(path: str) -> dict[int, torch.Tensor]:
    """Accepts either the full cache (list of entries) or a compact {"register_masks": {0: .., 1: ..}} file."""
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(obj, dict) and "register_masks" in obj:
        return {int(k): v.bool() for k, v in obj["register_masks"].items()}
    return register_masks_from_entries(obj)


# ── cleaning one map ──────────────────────────────────────────────────────────

def _remove_registers(h: torch.Tensor, register: torch.Tensor) -> torch.Tensor:
    h = h.clone()
    orig = h.sum().clamp_min(1e-12)
    h[register] = 0.0
    return h * (orig / h.sum().clamp_min(1e-12))


def _count_spikes(h: torch.Tensor, ratio: float) -> int:
    """Number of cells above `ratio` x their neighbour mean, measured on the normalised map."""
    hn = h / h.sum().clamp_min(1e-12)
    return int((hn / _neighbour_mean(hn).clamp_min(1e-12) > ratio).sum().item())


def _replace_spikes(h: torch.Tensor, ratio: float) -> torch.Tensor:
    orig = h.sum().clamp_min(1e-12)
    nm = _neighbour_mean(h)
    spike = h > ratio * nm.clamp_min(1e-12)
    out = h.clone()
    out[spike] = nm[spike]
    return out * (orig / out.sum().clamp_min(1e-12))


def _gauss3x3(h: torch.Tensor, sigma: float) -> torch.Tensor:
    x = torch.arange(-1, 2, dtype=h.dtype, device=h.device)
    yy, xx = torch.meshgrid(x, x, indexing="ij")
    k = torch.exp(-(xx ** 2 + yy ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    gh, gw = h.shape
    return F.conv2d(h.view(1, 1, gh, gw), k.view(1, 1, 3, 3), padding=1)[0, 0]


def clean_map(heat: torch.Tensor, register: torch.Tensor, ratio_thresh: float = 2.0,
              iters: int = 15, sigma: float = 0.8) -> torch.Tensor:
    """heat: flat [gh * gw] attention of one camera -> cleaned [gh, gw] float32 map."""
    grid = _grid(heat.numel())
    h = _remove_registers(heat.reshape(grid).float(), register)
    for _ in range(iters):
        # the stopping test uses 3x (as in the original code), the replacement uses ratio_thresh
        if _count_spikes(h, 3.0) == 0:
            break
        h = _replace_spikes(h, ratio_thresh)
    return _gauss3x3(h, sigma)
