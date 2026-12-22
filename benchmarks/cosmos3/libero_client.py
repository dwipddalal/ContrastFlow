"""LIBERO-PRO camera and action adapter for the Cosmos3 HTTP policy server."""

import base64
import io

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation


def request_item(obs, task):
    cameras = [obs[k][::-1, ::-1] for k in ("agentview_image", "robot0_eye_in_hand_image")]
    image = np.concatenate(cameras, axis=1)
    if image.shape != (256, 512, 3) or image.dtype != np.uint8:
        raise ValueError("Expected two 256 x 256 uint8 LIBERO RGB cameras")
    buf = io.BytesIO()
    Image.fromarray(image).save(buf, format="PNG")
    prompt = task.rstrip() + (" " if task.rstrip().endswith(".") else ". ")
    prompt += (
        "This video contains concatenated views from multiple camera perspectives. "
        "The left half shows the third-person view; the right half shows the wrist-mounted camera."
    )
    return {
        "task": task,
        "prompt": prompt,
        "domain_name": "libero",
        "image_size": 256,
        "image": base64.b64encode(buf.getvalue()).decode("ascii"),
        "gripper_qpos": np.asarray(obs["robot0_gripper_qpos"], dtype=float).tolist(),
    }


def simulator_chunk(raw):
    """Project the two predicted rotation columns onto SO(3) and binarize the gripper."""
    actions = np.asarray(raw, dtype=np.float32)
    if (
        actions.ndim != 2
        or actions.shape[0] != 16
        or actions.shape[1] < 10
        or not np.isfinite(actions[:, :10]).all()
    ):
        raise ValueError("Expected 16 finite pose and gripper predictions")
    a, b = actions[:, 3:6], actions[:, 6:9]
    matrix = np.stack((a, b, np.cross(a, b)), axis=-1)
    u, _, vt = np.linalg.svd(matrix)
    reflection = np.linalg.det(u @ vt) < 0
    u[reflection, :, -1] *= -1
    rot = Rotation.from_matrix(u @ vt).as_rotvec()
    grip = -np.sign(2 * actions[:, 9:10] - 1)
    return np.concatenate((actions[:, :3], rot, grip), axis=1)
