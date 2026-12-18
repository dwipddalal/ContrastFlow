"""pi0.5 (openpi, PyTorch) loading and the observation / action conversions around it.

The model, its normalisation statistics and the input / output transforms are openpi's own
(config "pi05_libero"): images resized to 224, quantile-normalised state, prompt tokenised
as "<BOS>{prompt}\\n" (pi05_libero has no discretised state in the prompt), actions
unnormalised and cut to the 7 LIBERO dims. Nothing here changes openpi's numerics.
"""
from __future__ import annotations

import dataclasses

import jax
import numpy as np
import torch
from PIL import Image

import openpi.models.model as _model
from openpi.policies import policy_config
from openpi.training import config as train_config


def load_policy(checkpoint: str, config: str = "pi05_libero", device: str | None = None):
    """-> (openpi Policy, PI0Pytorch model, torch device string). device None = cuda if available."""
    cfg = train_config.get_config(config)
    # The register-mask builder samples calibration frames with the same eager kernels as the guided policy.
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, pytorch_compile_mode=None))
    policy = policy_config.create_trained_policy(cfg, checkpoint, pytorch_device=device)
    return policy, policy._model, policy._pytorch_device          # noqa: SLF001


def make_observation(policy, obs_list, prompt: str, device):
    """obs_list: [(agent_u8 [224,224,3], wrist_u8 [224,224,3], state [8])] -> batched openpi Observation."""
    inputs = [{"observation/image": agent, "observation/wrist_image": wrist,
               "observation/state": state, "prompt": prompt} for agent, wrist, state in obs_list]
    return batch_observations(policy, inputs, device)


def batch_observations(policy, inputs, device):
    """Apply the checkpoint's input transform to each wire observation, then batch it."""
    per_env = []
    for raw in inputs:
        x = policy._input_transform(jax.tree.map(lambda v: v, raw))           # noqa: SLF001
        per_env.append(jax.tree.map(lambda v: torch.from_numpy(np.array(v)).to(device)[None, ...], x))
    batched = jax.tree.map(lambda *ts: torch.cat(list(ts), dim=0), *per_env)
    return _model.Observation.from_dict(batched), batched


def decode_actions(policy, batched, x):
    """Convert each normalized chunk to the action units and dimensions of the policy."""
    out = []
    for i in range(x.shape[0]):
        o = {"state": batched["state"][i:i + 1], "actions": x[i:i + 1]}
        o = jax.tree.map(lambda v: np.asarray(v[0, ...].detach().cpu()), o)
        out.append(np.asarray(policy._output_transform(o)["actions"]))       # noqa: SLF001
    return out


# ── LIBERO observation -> policy inputs (same as the openpi LIBERO example) ───

def quat2axisangle(quat):
    """Quaternion (x, y, z, w) -> axis-angle; adapted from robosuite's transform_utils.quat2axisangle (MIT)."""
    q = np.array(quat, dtype=np.float64)
    q[3] = max(-1.0, min(1.0, q[3]))
    den = np.sqrt(1.0 - q[3] * q[3])
    if den < 1e-6:
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * np.arccos(q[3])) / den).astype(np.float32)


def resize_with_pad_uint8(img, size=224):
    """Aspect-preserving PIL bilinear resize into a black size x size canvas (256 x 256 -> 224 x 224 here)."""
    pil = Image.fromarray(img)
    w, h = pil.size
    scale = size / max(w, h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    pil = pil.resize((nw, nh), Image.BILINEAR)
    canvas = Image.new("RGB", (size, size), (0, 0, 0))
    canvas.paste(pil, ((size - nw) // 2, (size - nh) // 2))
    return np.array(canvas, dtype=np.uint8)


def policy_inputs(obs):
    """One LIBERO observation dict -> (agent_u8, wrist_u8, state). Both images are rotated by 180
    degrees ([::-1, ::-1]) as in openpi's LIBERO training data, then resized (with padding) to 224."""
    agent = resize_with_pad_uint8(np.ascontiguousarray(obs["agentview_image"][::-1, ::-1]), 224)
    wrist = resize_with_pad_uint8(np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1]), 224)
    state = np.concatenate([np.array(obs["robot0_eef_pos"]), quat2axisangle(np.array(obs["robot0_eef_quat"])),
                            obs["robot0_gripper_qpos"]]).astype(np.float32)
    if state.shape[0] != 8:
        s8 = np.zeros(8, np.float32)
        s8[:min(8, state.shape[0])] = state[:min(8, state.shape[0])]
        state = s8
    return agent, wrist, state
