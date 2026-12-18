"""Contrast the instruction and generic caption in layer 24 of the checkpoint's Reasoner."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ._attention import (
    LayerAttention,
    attach_vit,
    caption_token_offsets,
    classify_caption_tokens,
    locate_task,
    qwen_target_hw,
)
from .masks import GENERIC, VIEWS, camera_views, contrast_maps, libero_views
from .words import query_words


@dataclass
class Plan:
    T: int
    img_idx: np.ndarray
    rows: list[int]
    blocks: list


@dataclass
class Evidence:
    maps: dict
    holding: bool
    active: bool


class Reasoner(LayerAttention):
    def __init__(self, service, *, libero):
        from cosmos_framework.data.generator.processors import build_processor

        checkpoint = Path(service.setup_args.checkpoint_path)
        lm = service.model.net.language_model
        if getattr(lm, "visual", None) is not None:
            # Reattach from the snapshot, including its non-persistent rotary buffer.
            del lm.visual
        attach_vit(lm, checkpoint / "vision_encoder")
        super().__init__(lm)
        self.libero = libero
        self.proc = getattr(service.model, "vlm_processor", None)
        if self.proc is None or (
            libero and Path(str(getattr(self.proc, "name", ""))).resolve() != checkpoint.resolve()
        ):
            self.proc = build_processor(str(checkpoint))
        self.tok = self.proc.tokenizer
        self.ip = self.proc.processor.image_processor
        self.system = getattr(service.model.vlm_config, "use_system_prompt", False)

    def encode(self, views, caption):
        size = self.ip.size
        min_pixels = getattr(self.ip, "min_pixels", None) or size.get("shortest_edge", 56**2)
        max_pixels = getattr(self.ip, "max_pixels", None) or size.get("longest_edge", 28**2 * 1280)
        content = []
        for label, image in views:
            h, w = qwen_target_hw(
                *image.shape[:2], self.ip.patch_size * self.ip.merge_size, min_pixels, max_pixels
            )
            content.extend(
                [
                    {"type": "text", "text": label},
                    {
                        "type": "image",
                        "image": Image.fromarray(image),
                        "min_pixels": h * w,
                        "max_pixels": h * w,
                    },
                ]
            )
        content.append({"type": "text", "text": caption})
        messages = []
        if self.system:
            from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import _SYSTEM_PROMPT_IMAGE

            messages.append({"role": "system", "content": [{"type": "text", "text": _SYSTEM_PROMPT_IMAGE}]})
        messages.append({"role": "user", "content": content})
        return self.proc.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_tensors="pt"
        )

    def plan(self, enc, views, caption, task):
        ids = enc["input_ids"].cpu().numpy().reshape(-1)
        cfg = self.lm.config
        starts = np.flatnonzero(ids == cfg.vision_start_token_id)
        ends = np.flatnonzero(ids == cfg.vision_end_token_id)
        blocks, columns, offset = [], [], 0
        for view, start, end, grid in zip(views, starts, ends, enc["image_grid_thw"].tolist(), strict=True):
            t, h, w = grid
            merge = self.ip.merge_size
            if t != 1 or h % merge or w % merge:
                raise ValueError(f"Invalid camera grid {grid}")
            h, w = h // merge, w // merge
            idx = np.arange(start + 1, end)
            if len(idx) != h * w or not np.all(ids[idx] == cfg.image_token_id):
                raise ValueError(f"Camera tokens do not match the {view} grid")
            columns.append(idx)
            blocks.append((view, offset, (h, w)))
            offset += len(idx)
        first = int(ends[-1]) + 1
        last = first + np.flatnonzero(ids[first:] == self.tok.convert_tokens_to_ids("<|im_end|>"))[0]
        rows = list(range(first, last))
        if task is not None:
            offsets, _ = caption_token_offsets(self.tok, caption, ids[first:last])
            span, _ = locate_task(caption, task)
            rows = (first + np.flatnonzero(classify_caption_tokens(caption, offsets, span))).tolist()
        if not rows:
            raise ValueError(f"No query tokens found in {caption!r} for {task!r}")
        return Plan(len(ids), np.concatenate(columns), rows, blocks)

    def word_rows(self, enc, rows, words):
        ids = enc["input_ids"].reshape(-1).tolist()
        pieces = self.tok.convert_ids_to_tokens([ids[r] for r in rows])
        groups = []
        for row, piece in zip(rows, pieces):
            if not groups or piece.startswith("Ġ"):
                groups.append([])
            groups[-1].append((row, piece))
        return [
            row
            for group in groups
            if "".join(p for _, p in group).replace("Ġ", "").lower().strip(".,") in words
            for row, _ in group
        ]

    @torch.inference_mode()
    def observe(self, observation, caption, task, holding):
        from cosmos_framework.model.generator.reasoner.qwen3_vl.utils import get_image_features

        views = libero_views(observation) if self.libero else camera_views(observation, 3.0)[0]
        names = ("wrist", "ext1") if self.libero else VIEWS
        enc = self.encode(views, caption)
        gen = self.encode(views, GENERIC)
        plan = self.plan(enc, names, caption, task)
        generic = self.plan(gen, names, GENERIC, None)
        if plan.blocks != generic.blocks or not torch.equal(enc["pixel_values"], gen["pixel_values"]):
            raise ValueError("The two prompts produced different camera inputs")
        rows, other = plan.rows, []
        active = True
        if self.libero:
            obj, dest = query_words(task)
            obj_rows = self.word_rows(enc, rows, obj)
            dest_rows = self.word_rows(enc, rows, dest)
            active = not holding or bool(dest)
            if holding and dest_rows:
                rows, other = dest_rows, obj_rows or plan.rows
            elif obj_rows:
                rows, other = obj_rows, dest_rows if not holding else []
        pixels, grid = enc["pixel_values"].to(self.device), enc["image_grid_thw"].to(self.device)
        features, deep = get_image_features(self.lm, pixels, grid)
        features = torch.cat(features).to(self.lm.model.embed_tokens.weight)
        inputs = features, deep
        q = self._rows_at_layer(enc, inputs, np.asarray(rows + other), plan).double()
        g = self._rows_at_layer(gen, inputs, np.asarray(generic.rows), generic).double().mean(0).cpu().numpy()
        alt = q[len(rows) :].mean(0).cpu().numpy() if other else None
        maps = contrast_maps(q[: len(rows)].mean(0).cpu().numpy(), g, alt, plan.blocks, libero=self.libero)
        return Evidence(maps, holding, active)
