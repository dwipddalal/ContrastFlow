"""Camera preprocessing and evidence masks for Cosmos3 policies."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

VIEWS = ("wrist", "ext1", "ext2")


LABELS = {"wrist": "Wrist camera:", "ext1": "Exterior camera 1:", "ext2": "Exterior camera 2:"}


VIEW_KEYS = {
    "wrist": "observation/wrist_image_left",
    "ext1": "observation/exterior_image_1_left",
    "ext2": "observation/exterior_image_2_left",
}


GENERIC = "Write a general description of the images."


CAM_H, CAM_W = 360, 640


def gsmooth(x: np.ndarray, s: float) -> np.ndarray:
    """Separable Gaussian with replicated boundaries."""
    r = max(1, int(np.ceil(2 * s)))
    k = np.exp(-(np.arange(-r, r + 1) ** 2) / (2 * s * s))
    k /= k.sum()
    p = np.pad(x, [(0, 0)] * (x.ndim - 2) + [(r, r), (0, 0)], mode="edge")
    h = x.shape[-2]
    y = sum(k[i] * p[..., i : i + h, :] for i in range(2 * r + 1))
    p = np.pad(y, [(0, 0)] * (x.ndim - 1) + [(r, r)], mode="edge")
    w = x.shape[-1]
    return sum(k[i] * p[..., i : i + w] for i in range(2 * r + 1))


def _overlap(intervals: list[tuple[int, int]], n: int, size: int) -> np.ndarray:
    e = np.arange(n + 1) * size / n
    W = np.zeros((len(intervals), n))
    for k, (a, b) in enumerate(intervals):
        W[k] = np.clip(np.minimum(b, e[1:]) - np.maximum(a, e[:-1]), 0, None)
    return W


def camera_views(obs: dict[str, Any], scale: float) -> tuple[list[tuple[str, np.ndarray]], str]:
    """[(label, uint8 image)] for wrist / ext1 / ext2 at (360 scale) x (640 scale), and the source used."""
    from PIL import Image

    W, H = round(CAM_W * scale), round(CAM_H * scale)
    if all(obs.get(VIEW_KEYS[v]) is not None for v in VIEWS):
        src, imgs = "obs", {v: np.asarray(obs[VIEW_KEYS[v]], dtype=np.uint8) for v in VIEWS}
        for v, im in imgs.items():
            if im.shape[:2] != (CAM_H, CAM_W):
                raise ValueError(f"{VIEW_KEYS[v]} is {im.shape[:2]}, expected {(CAM_H, CAM_W)}")
    else:
        comp = np.asarray(obs["observation/image"], dtype=np.uint8)
        if comp.shape[:2] != (540, 640):
            raise ValueError(f"composite is {comp.shape[:2]}, expected (540, 640)")
        src = "composite"
        imgs = {"wrist": comp[:360], "ext1": comp[360:540, :320], "ext2": comp[360:540, 320:]}
    out = []
    for v in VIEWS:
        im = np.ascontiguousarray(imgs[v])
        if im.shape[:2] != (H, W):
            im = np.asarray(Image.fromarray(im).resize((W, H), Image.BICUBIC))
        out.append((LABELS[v], im))
    return out, src


def area_mean_to_tokens(pm: np.ndarray, n_h: int, n_w: int, view_h: float, view_w: float) -> np.ndarray:
    """Average the probe evidence over each output cell."""
    pm = np.asarray(pm, dtype=np.float64)
    ys = [(view_h * r / n_h, view_h * (r + 1) / n_h) for r in range(n_h)]
    xs = [(view_w * c / n_w, view_w * (c + 1) / n_w) for c in range(n_w)]
    wy, wx = _overlap(ys, pm.shape[0], view_h), _overlap(xs, pm.shape[1], view_w)
    return (wy @ pm @ wx.T) / np.outer(wy.sum(1), wx.sum(1))


def _filt3(x: np.ndarray, f) -> np.ndarray:
    p = np.pad(x, 1, mode="edge")
    h, w = x.shape
    return f(np.stack([p[i : i + h, j : j + w] for i in range(3) for j in range(3)], 0), 0)


def open3x3(x: np.ndarray) -> np.ndarray:
    """grey opening: 3 x 3 min filter, then 3 x 3 max filter (edge replicate)."""
    return _filt3(_filt3(x, np.min), np.max)


def libero_views(image):
    from PIL import Image

    image = np.asarray(image)
    if image.shape != (256, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected uint8 agentview | wrist RGB of shape (256, 512, 3)")
    return [
        (label, np.asarray(Image.fromarray(view).resize((768, 768), Image.BICUBIC)))
        for label, view in (("Wrist camera:", image[:, 256:]), ("Third-person camera:", image[:, :256]))
    ]


def contrast_maps(q, generic, other, blocks, *, libero):
    eps = (0.01 if libero else 0.001) * generic.mean()
    if libero and other is not None:
        ratio = np.log(q + eps) - 0.75 * np.log(generic + eps) - 0.25 * np.log(other + eps)
    else:
        ratio = np.log(q + eps) - np.log(generic + eps)
    ratio = np.clip(ratio, -6, 6)
    maps = {}
    for view, offset, (h, w) in blocks:
        grid = ratio[offset : offset + h * w].reshape(h, w)
        score = 2 * gsmooth(open3x3(grid), 1) if libero else gsmooth(grid, 1)
        maps[view] = np.exp(score)
    return maps


def _select(scores, fraction, kernel, device):
    scores = torch.as_tensor(scores, dtype=torch.float32, device=device)
    if kernel > 1:
        pad = kernel // 2
        padded = F.pad(scores[None, None], (pad,) * 4, mode="replicate")
        scores = F.avg_pool2d(padded, kernel, stride=1)[0, 0]
    order = torch.argsort(scores.flatten(), descending=True, stable=True)
    chosen = torch.zeros_like(order, dtype=torch.bool)
    chosen[order[: max(1, round(fraction * order.numel()))]] = True
    return chosen.view(scores.shape)


def _droid_latent_mask(maps, height, width, device):
    if (height + 1) // 2 != 17 or width != 40:
        raise ValueError(f"Unexpected DROID latent grid {height} x {width}")
    # Each policy token covers 32 x 32 pixels of a wrist-over-exteriors canvas.
    # Row 11 straddles the camera boundary at pixel 360. Row 16 is cropped by the VAE.
    rows = [(32 * r, min(32 * (r + 1), 16 * height, 540)) for r in range(17)]
    cols = [(32 * c, 32 * (c + 1)) for c in range(20)]
    wrist = maps["wrist"]
    scores = _overlap(rows, wrist.shape[0], CAM_H) @ wrist @ _overlap(cols, wrist.shape[1], CAM_W).T

    # Each exterior view occupies half its native width and height on the canvas.
    exterior_rows = [(2 * (a - CAM_H), 2 * (b - CAM_H)) for a, b in rows[11:]]
    exterior_cols = [(64 * c, 64 * (c + 1)) for c in range(10)]
    tokens = torch.zeros((17, 20), dtype=torch.bool, device=device)
    tokens[:11] = _select(scores[:11] / 1024, 0.30, 3, device)
    for camera, columns in (("ext1", slice(0, 10)), ("ext2", slice(10, 20))):
        view = maps[camera]
        y = _overlap(exterior_rows, view.shape[0], CAM_H)
        x = _overlap(exterior_cols, view.shape[1], CAM_W)
        # Rank by evidence removed per full token, including the wrist part of row 11.
        combined = scores[11:, columns] + (y @ view @ x.T) / 4
        tokens[11:, columns] = _select(combined / 1024, 0.30, 1, device)
    return tokens.repeat_interleave(2, 0).repeat_interleave(2, 1)[:height]


def latent_mask(maps, height, width, device, *, libero, holding):
    if not libero:
        return _droid_latent_mask(maps, height, width, device)
    if width % 2:
        raise ValueError("LIBERO needs equal width agent and wrist views")
    mask = torch.zeros(height, width, dtype=torch.bool, device=device)
    view = "ext1" if holding else "wrist"
    scores = area_mean_to_tokens(maps[view], height, width // 2, 256, 256)
    half = slice(0, width // 2) if holding else slice(width // 2, width)
    mask[:, half] = _select(scores, 0.05, 1 if holding else 3, device)
    return mask
