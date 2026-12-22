"""Selected rows of causal text-to-image attention in the Cosmos3 Reasoner."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np


def qwen_target_hw(h: int, w: int, factor: int, min_pixels: int, max_pixels: int) -> tuple[int, int]:
    """The (height, width) the Qwen2-VL image processor resizes to (transformers smart_resize)."""
    try:
        from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize

        return tuple(
            int(v) for v in smart_resize(h, w, factor=factor, min_pixels=min_pixels, max_pixels=max_pixels)
        )
    except ImportError:  # pragma: no cover - replica of transformers 4.57 smart_resize
        h_bar = max(factor, round(h / factor) * factor)
        w_bar = max(factor, round(w / factor) * factor)
        if h_bar * w_bar > max_pixels:
            beta = math.sqrt((h * w) / max_pixels)
            h_bar = max(factor, math.floor(h / beta / factor) * factor)
            w_bar = max(factor, math.floor(w / beta / factor) * factor)
        elif h_bar * w_bar < min_pixels:
            beta = math.sqrt(min_pixels / (h * w))
            h_bar = math.ceil(h * beta / factor) * factor
            w_bar = math.ceil(w * beta / factor) * factor
        return int(h_bar), int(w_bar)


def _nonspace(text: str, a: int, b: int) -> int:
    return sum(1 for ch in text[a:b] if not ch.isspace()) if b > a else 0


def locate_task(caption: str, task: str | None) -> tuple[tuple[int, int] | None, str]:
    """Find the instruction in the policy caption, including JSON-escaped text."""
    if not task or not isinstance(task, str):
        return None, "no_task_text"
    for mode, needle in (
        ("exact", task),
        ("json_escaped", json.dumps(task)[1:-1]),
        ("stripped", task.strip()),
    ):
        if needle:
            i = caption.find(needle)
            if i >= 0:
                return (i, i + len(needle)), mode
    needle = task.strip().lower()
    i = caption.lower().find(needle) if needle else -1
    if i >= 0:
        return (i, i + len(needle)), "case_insensitive"
    return None, "not_found"


def caption_token_offsets(
    tokenizer: Any, caption: str, cap_ids: Sequence[int]
) -> tuple[list[tuple[int, int]] | None, str]:
    """Caption-relative char span of every caption token. The caption follows a special token
    (<|vision_end|>) in the understanding prompt and '\\n' in the policy prompt, so tokenizing the caption on
    its own reproduces the ids (asserted); otherwise fall back to cumulative decoding."""
    ids = [int(t) for t in cap_ids]
    try:
        enc = tokenizer(caption, add_special_tokens=False, return_offsets_mapping=True)
        if [int(t) for t in enc["input_ids"]] == ids:
            return [(int(a), int(b)) for a, b in enc["offset_mapping"]], "offset_mapping"
    except (TypeError, ValueError, NotImplementedError):  # Slow tokenizers may lack offsets.
        # Fall through to cumulative decoding with the same tokenizer.
        pass
    offs: list[tuple[int, int]] = []
    prev = 0
    for i in range(len(ids)):
        cur = len(
            tokenizer.decode(ids[: i + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False)
        )
        offs.append((prev, cur))
        prev = cur
    full = tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
    if full != caption:
        return None, "unavailable"
    return offs, "cumulative_decode"


def classify_caption_tokens(
    caption: str, offsets: Sequence[tuple[int, int]] | None, task_span: tuple[int, int] | None
) -> np.ndarray:
    """bool [n_cap], True = task token. A token is part of the instruction if more non-space characters are inside the span than outside;
    whitespace-only tokens by their centre. No span (or no offsets) -> every token is meta."""
    if offsets is None:
        return np.zeros(0, dtype=bool)
    out = np.zeros(len(offsets), dtype=bool)
    if task_span is None:
        return out
    ta, tb = task_span
    for j, (ra, rb) in enumerate(offsets):
        t_ov = _nonspace(caption, max(ra, ta), min(rb, tb))
        m_ov = _nonspace(caption, ra, rb) - t_ov
        if t_ov == 0 and m_ov == 0:
            out[j] = ta <= (ra + rb) / 2.0 < tb
        else:
            out[j] = t_ov > m_ov
    return out


def attach_vit(lm: Any, vit_dir: Path) -> Any:
    """Load the snapshot's visual encoder and initialize its non-persistent rotary buffer."""
    import torch
    from cosmos_framework.model.generator.reasoner.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig
    from cosmos_framework.model.generator.reasoner.qwen3_vl.qwen3_vl import Qwen3VLVisionModel
    from safetensors.torch import load_file

    cfg = Qwen3VLVisionConfig(**json.loads((vit_dir / "config.json").read_text()))
    ref = lm.model.embed_tokens.weight
    with torch.device("meta"):
        vis = Qwen3VLVisionModel._from_config(cfg)
    vis = vis.to_empty(device=ref.device)
    vis.load_state_dict(load_file(str(vit_dir / "model.safetensors"), device="cpu"), strict=True)
    vis = vis.to(dtype=ref.dtype)
    vis.rotary_pos_emb.init_weights(buffer_device=ref.device)  # fp32 inv_freq (non-persistent buffer)
    vis.eval()
    vis.requires_grad_(False)
    lm.visual = vis
    return vis


class _StopPrefill(Exception):
    """The requested layer has finished, so later layers can be skipped."""


def selected_attention(query, key, rows, cols, scale):
    import torch

    _, length, heads, dim = query.shape
    kv_heads = key.shape[2]
    q = query[0].index_select(0, rows).float()
    k = key[0].float()
    scores = torch.einsum("qkgd,nkd->kgqn", q.reshape(len(rows), kv_heads, heads // kv_heads, dim), k)
    scores = scores.reshape(heads, len(rows), length)
    future = torch.arange(length, device=scores.device)[None, :] > rows[:, None]
    probs = torch.softmax((scores * scale).masked_fill(future, float("-inf")), dim=-1)
    return probs.index_select(2, cols).mean(0)


class LayerAttention:
    def __init__(self, lm):
        self.lm = lm
        self.device = lm.model.embed_tokens.weight.device

    @contextmanager
    def capture(self, rows, cols, length):
        from unittest.mock import patch

        from cosmos_framework.model.generator.mot import unified_mot

        layer = self.lm.model.layers[24].self_attn
        forward = layer.reasoner_forward
        result = []

        def attention(*args, **kwargs):
            def argument(i, name, default=None):
                return kwargs[name] if name in kwargs else args[i] if len(args) > i else default

            q, k = argument(0, "query"), argument(1, "key")
            if tuple(q.shape) != (1, length, layer.num_attention_heads, layer.head_dim):
                raise ValueError(f"Unexpected Reasoner query shape {q.shape}")
            if tuple(k.shape) != (1, length, layer.num_key_value_heads, layer.head_dim):
                raise ValueError(f"Unexpected Reasoner key shape {k.shape}")
            scale = argument(5, "scale")
            result.append(
                selected_attention(q, k, rows, cols, layer.head_dim**-0.5 if scale is None else scale)
            )
            raise _StopPrefill

        def capture_layer(*args, **kwargs):
            with patch.object(unified_mot, "imaginaire_attention", attention):
                return forward(*args, **kwargs)

        with patch.object(layer, "reasoner_forward", capture_layer):
            yield result

    def _rows_at_layer(self, enc: Any, feats: Any, rows_abs: np.ndarray, plan: Any) -> Any:
        import torch
        from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import (
            get_placeholder_mask,
            get_rope_index,
        )

        lm = self.lm
        ids = enc["input_ids"].reshape(1, -1).to(self.device)
        am = enc["attention_mask"].reshape(1, -1).to(self.device)
        grid = enc["image_grid_thw"].to(self.device)
        image_embeds, deepstack = feats
        emb = lm.model.embed_tokens(ids).clone()
        image_mask, _ = get_placeholder_mask(lm, ids, inputs_embeds=emb, image_features=image_embeds)
        emb = emb.masked_scatter(image_mask, image_embeds)
        vmask = image_mask[..., 0]
        ds = [e.to(device=emb.device, dtype=emb.dtype) for e in deepstack]
        pos, _ = get_rope_index(
            lm, input_ids=ids, image_grid_thw=grid, video_grid_thw=None, attention_mask=am
        )
        vpos = torch.nonzero(vmask[0]).reshape(-1).cpu().numpy()
        if not np.array_equal(vpos, plan.img_idx):
            raise RuntimeError("visual mask does not match the plan's image tokens")
        rows = torch.as_tensor(np.asarray(rows_abs, dtype=np.int64), device=self.device)
        cols = torch.as_tensor(np.asarray(plan.img_idx, dtype=np.int64), device=self.device)
        with self.capture(rows, cols, plan.T) as result:
            try:
                lm.model.reasoner_forward(
                    input_ids=None,
                    cache=None,
                    position_ids=pos,
                    inputs_embeds=emb,
                    visual_pos_masks=vmask,
                    deepstack_visual_embeds=ds,
                )
            except _StopPrefill:
                pass
        if len(result) != 1:
            raise RuntimeError("Layer 24 did not expose its attention query and keys")
        return result[0]
