"""Batch Cosmos3 DROID observations with an independent noise seed per action chunk."""

import logging
from collections import Counter
from hashlib import sha256

import numpy as np
from policies.cosmos3.client import Cosmos3Client

logger = logging.getLogger(__name__)
RUNAWAY_LIMIT = 1000.0


def _invalid_position(view):
    for field in ("joint_position", "gripper_position"):
        values = view[field]
        if not np.isfinite(values).all():
            return f"nonfinite {field}"
        if (np.abs(values) > RUNAWAY_LIMIT).any():
            return f"{field} out of range"
    return None


class BatchedCosmos3Client(Cosmos3Client):
    def __init__(self, host, port, task, check_identity, *, episode_offset=0):
        self.task = task
        self.episode_offset = episode_offset
        self.check_identity = check_identity
        self.chunk_numbers = Counter()
        self._held_envs = set()
        self._last_actions = {}
        super().__init__(remote_host=host, remote_port=port)

    def begin_episode(self, episode_idx):
        super().begin_episode(episode_idx)
        self._held_envs.clear()
        self._last_actions.clear()

    def _connect(self):
        transport = super()._connect()
        identity = transport.server_metadata.get("robolab", {})
        if identity.get("model") != "Cosmos3-Nano-Policy-DROID" or not transport.server_metadata.get(
            "batched"
        ):
            raise ValueError("Expected the Cosmos3 RoboLab-120 server")
        self.check_identity(identity)
        return transport

    def infer(self, obs, instruction, *, env_id=0):
        return self.infer_batch(obs, instruction, env_ids=[env_id])[env_id]

    def infer_batch(self, obs, instruction, *, env_ids):
        views = {i: self._extract_observation(obs, env_id=i) for i in env_ids}
        live_ids = []
        for i, view in views.items():
            if i in self._held_envs:
                continue
            reason = _invalid_position(view)
            if reason is None:
                live_ids.append(i)
                continue
            self._held_envs.add(i)
            self._last_actions.setdefault(i, np.zeros(8, dtype=np.float32))
            logger.warning(
                "%s episode %s, env %s: %s. Holding for the rest of the episode.",
                self.task, self._eval_episode_idx, i, reason,
            )

        refresh = [i for i in live_ids if self._needs_refresh(i)]
        while refresh:
            requests, seeds = [], []
            for i in refresh:
                source = views[i]
                req = self._pack_request(source, instruction)
                for camera, key in (
                    ("wrist", "wrist_image_left"),
                    ("left", "exterior_image_1_left"),
                    ("right", "exterior_image_2_left"),
                ):
                    req[f"observation/{key}"] = np.ascontiguousarray(source[camera + "_image"])
                slot = self.episode_offset + i
                digest = sha256(f"0|{self.task}|{slot}|{self.chunk_numbers[i]}".encode()).digest()
                seed = int.from_bytes(digest[:4], "big") & 0x7FFFFFFF
                req["ceg/noise_seed"] = seed
                seeds.append(seed)
                requests.append(req)
            reply = self._infer_with_retry({"batch": requests})
            actions = np.asarray(reply["actions"])
            if reply.get("noise_seeds") != seeds or actions.shape != (len(refresh), 32, 8):
                raise ValueError("Unexpected Cosmos3 action shape or noise seeds")
            for i, chunk in zip(refresh, actions):
                self._set_chunk(i, self._postprocess_chunk(chunk))
                self.chunk_numbers[i] += 1
            refresh = [i for i in live_ids if self._needs_refresh(i)]

        results = {}
        for i, view in views.items():
            if i in self._held_envs:
                action = self._last_actions[i].copy()
            else:
                action = self._next_action(i)
                self._last_actions[i] = action.copy()
            results[i] = {"action": action, "viz": self._build_visualization(view)}
        return results
