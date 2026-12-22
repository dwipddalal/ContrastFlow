"""Batch the pinned RoboLab DROID client's requests across environments that need a new chunk."""

import numpy as np
from policies.pi0_family.client import Pi0DroidJointposClient


class BatchedRoboLabClient(Pi0DroidJointposClient):
    def __init__(self, host, port, check_identity):
        self.check_identity = check_identity
        super().__init__(remote_host=host, remote_port=port, policy_variant="pi05", open_loop_horizon=15)

    def _connect(self):
        connection = super()._connect()
        metadata = connection.get_server_metadata()
        identity = metadata.get("robolab", {})
        if not metadata.get("batched") or identity.get("benchmark") != "RoboLab-120" or "model.safetensors" not in identity:
            raise ValueError("Expected the RoboLab-120 policy server from serve.py")
        self.check_identity(identity)
        return connection

    def infer_batch(self, obs, instruction, *, env_ids):
        views = {i: self._extract_observation(obs, env_id=i) for i in env_ids}
        refresh = [i for i in env_ids if self._needs_refresh(i)]
        while refresh:
            batch = [self._pack_request(views[i], instruction) for i in refresh]
            actions = np.asarray(self._infer_with_retry({"batch": batch})["actions"])
            if actions.shape != (len(refresh), 15, 8):
                raise ValueError(f"Unexpected DROID action shape {actions.shape}")
            for i, chunk in zip(refresh, actions):
                self._set_chunk(i, self._postprocess_chunk(chunk))
            # A reconnect clears cached chunks, including ones outside the request.
            refresh = [i for i in env_ids if self._needs_refresh(i)]
        return {i: {"action": self._next_action(i), "viz": self._build_visualization(views[i])} for i in env_ids}
