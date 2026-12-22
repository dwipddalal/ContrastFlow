"""Serve the RoboLab-120 π0.5-DROID joint-position policy over OpenPI's WebSocket protocol."""

import argparse
import dataclasses
import hashlib
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


class RoboLabPolicy:
    def __init__(self, checkpoint, *, device="cuda"):
        from openpi import transforms
        from openpi.models.model import ModelType
        from openpi.policies import droid_policy, policy_config
        from openpi.training import config

        from contrastflow.guidance import ContrastFlow
        from contrastflow.sinks import load_register_masks

        droid = config.get_config("pi05_droid")
        data = dataclasses.replace(droid.data, data_transforms=lambda model: transforms.Group(
            inputs=[droid_policy.DroidInputs(model_type=ModelType.PI05)],
            outputs=[transforms.AbsoluteActions(transforms.make_bool_mask(7, -1)), droid_policy.DroidOutputs()],
        ))
        jointpos = dataclasses.replace(droid, name="pi05_droid_jointpos", data=data,
                                       model=dataclasses.replace(droid.model, pytorch_compile_mode=None))
        self.policy = policy_config.create_trained_policy(jointpos, checkpoint, pytorch_device=device)
        self.device = self.policy._pytorch_device
        masks = load_register_masks(ROOT / "register_masks/register_masks_robolab120.pt")
        self.sampler = ContrastFlow(self.policy._model, masks, omega=1.0,
                                    rho=0.15, layer=12, cameras=(0, 1), num_steps=10,
                                    zero_init_k=1, project_negative=True)

    def infer(self, request):
        import numpy as np
        from contrastflow.policy import batch_observations, decode_actions

        batch = request["batch"] if "batch" in request else [request]
        if not 1 <= len(batch) <= 10:
            raise ValueError("Expected one to ten RoboLab observations")
        obs, inputs = batch_observations(self.policy, batch, self.device)
        chunk = self.sampler.sample(obs, self.device)
        # The DROID runtime decodes absolute joint targets from float32 normalized state.
        inputs["state"] = inputs["state"].float()
        actions = np.stack(decode_actions(self.policy, inputs, chunk)).astype(np.float32)
        return {"actions": actions if "batch" in request else actions[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=8000, type=int)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer

    policy = RoboLabPolicy(args.checkpoint, device=args.device)
    identity = {"benchmark": "RoboLab-120", "policy": "contrastflow"}
    for name in ("model.safetensors", "assets/droid/norm_stats.json"):
        with (args.checkpoint / name).open("rb") as source:
            identity[name] = hashlib.file_digest(source, "sha256").hexdigest()
    WebsocketPolicyServer(policy=policy, host=args.host, port=args.port,
                          metadata={"batched": True, "robolab": identity}).serve_forever()


if __name__ == "__main__":
    main()
