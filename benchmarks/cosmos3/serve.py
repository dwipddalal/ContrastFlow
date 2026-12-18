"""Serve a Cosmos3 action policy with the saved benchmark's ContrastFlow configuration."""

from __future__ import annotations

import argparse
import json
import tempfile
import threading
import time
from pathlib import Path
from unittest.mock import patch


def serve_robolab(args):
    import numpy as np
    import torch
    from cosmos_framework.scripts import action_policy_server_robolab as native

    from benchmarks.robolab.cosmos3_protocol import CONFIGURATION
    from contrastflow.cosmos3.evidence import Reasoner
    from contrastflow.cosmos3.guidance import velocity_builder

    class Service(native.RobolabPolicyService):
        def _build_setup_args(self, args, parallelism_overrides):
            setup = super()._build_setup_args(args, parallelism_overrides)
            setup.use_torch_compile = False
            setup.use_cuda_graphs = False
            return setup

        @torch.inference_mode()
        def infer(self, request):
            batched = "batch" in request
            observations = request["batch"] if batched else [request]
            if not observations:
                raise ValueError("Empty observation batch")
            with self._lock:
                start = time.monotonic()
                seeds, actions = [], []
                for offset in range(0, len(observations), args.max_batch_size):
                    chunk = observations[offset : offset + args.max_batch_size]
                    items = [self._build_sample(obs) for obs in chunk]
                    inputs = [native._build_data_batch_from_sample(s) for s in items]
                    batch = {k: [v for sample in inputs for v in sample[k]] for k in inputs[0]}
                    chunk_seeds = [
                        int(obs["ceg/noise_seed"]) if "ceg/noise_seed" in obs else self._next_seed()
                        for obs in chunk
                    ]
                    evidence = []
                    for obs, item in zip(chunk, items):
                        evidence.append(
                            self.reasoner.observe(obs, item["ai_caption"], obs["prompt"], holding=False)
                        )
                    output = self.model.generate_samples_from_batch(
                        batch,
                        guidance=3.0,
                        num_steps=4,
                        shift=5.0,
                        seed=chunk_seeds,
                        velocity_postprocess_builder=velocity_builder(evidence, libero=False),
                    )
                    for i, obs in enumerate(chunk):
                        formatted = self._format_outputs(
                            obs, {"action": [output["action"][i]]}, start_time=start
                        )
                        actions.append(formatted["action"])
                    seeds.extend(chunk_seeds)
                if not np.isfinite(actions).all():
                    raise ValueError("Cosmos3 returned nonfinite actions")
                return (
                    {"actions": np.stack(actions), "noise_seeds": seeds}
                    if batched
                    else {"action": actions[0]}
                )

    service = Service(native.RobolabServerArgs(checkpoint_path=str(args.checkpoint)))
    service.reasoner = Reasoner(service, libero=False)
    identity = {
        "benchmark": "RoboLab-120",
        "model": "Cosmos3-Nano-Policy-DROID",
        "checkpoint": str(args.checkpoint),
        "method": "ContrastFlow",
        "configuration": CONFIGURATION,
    }
    server = native._load_openpi_websocket_policy_server()
    server(
        policy=service, host=args.host, port=args.port, metadata={"robolab": identity, "batched": True}
    ).serve_forever()


def libero_config(checkpoint):
    text = (checkpoint / "config.json").read_text()
    for old, new in (
        ("projects.cosmos3.cosmos3.", "projects.cosmos3.vfm."),
        ("projects/cosmos3/cosmos3/", "projects/cosmos3/vfm/"),
    ):
        text = text.replace(old, new)
    config = json.loads(text)
    model = config["model"]["config"]
    tok = model["vlm_config"]["tokenizer"]
    if str(tok.get("_target_", tok.get("_target", ""))).endswith("create_qwen2_tokenizer_with_download"):
        tok["config_variant"] = "hf"
    if isinstance(model.get("sound_tokenizer"), dict) and (checkpoint / "sound_tokenizer").is_dir():
        model["sound_tokenizer"]["from_checkpoint"] = True
    return config


def serve_libero(args):
    from http.server import ThreadingHTTPServer

    import numpy as np
    import torch
    from cosmos_framework.scripts import action_policy_server_libero as native

    from contrastflow.cosmos3.evidence import Reasoner
    from contrastflow.cosmos3.guidance import velocity_builder

    class ServerArgs(native.ActionServerArgs):
        def build_setup_overrides(self):
            setup = super().build_setup_overrides()
            setup.guardrails = False
            setup.use_torch_compile = False
            setup.use_cuda_graphs = False
            return setup

    class Service(native.ActionModelService):
        def get_info(self):
            return {
                **super().get_info(),
                "contrastflow": {
                    "model": "Cosmos3-Nano-Policy-LIBERO-All-5K",
                    "checkpoint": str(args.checkpoint),
                    "method": "ContrastFlow",
                },
            }

        def predict_policy(self, req):
            return {"action": self.predict_policy_batch([req])["actions"][0]}

        @torch.inference_mode()
        def predict_policy_batch(self, requests):
            with self.request_lock:
                evidence = []
                for req in requests:
                    prep = self._prep_policy_item(req)
                    qpos = np.asarray(req["gripper_qpos"], dtype=np.float64).reshape(-1)
                    if qpos.size != 2 or not np.isfinite(qpos).all() or qpos[0] - qpos[1] < -0.005:
                        raise ValueError("Expected two finite Panda finger joint positions")
                    holding = np.clip(1 - (qpos[0] - qpos[1]) / 0.08, 0, 1) > 0.1
                    image = prep["img_chw_uint8"].permute(1, 2, 0).cpu().numpy()
                    evidence.append(
                        self.reasoner.observe(image, prep["augmented_prompt"], req["task"], holding)
                    )
                generate = self.model.generate_samples_from_batch
                builder = velocity_builder(evidence, libero=True)

                def guided(batch, **kwargs):
                    return generate(batch, velocity_postprocess_builder=builder, shift=5.0, **kwargs)

                with patch.object(self.model, "generate_samples_from_batch", guided):
                    return super().predict_policy_batch(requests)

    stats = args.action_stats or (
        Path(native.__file__).parents[1]
        / "data/generator/action/normalizer_stats/libero_native_frame_wise_relative_rot6d.json"
    )
    with tempfile.TemporaryDirectory() as directory:
        config = Path(directory) / "config.json"
        config.write_text(json.dumps(libero_config(args.checkpoint)))
        checkpoint = native.CheckpointOverrides(checkpoint_path=str(args.checkpoint), config_file=str(config))
        settings = ServerArgs(
            checkpoint=checkpoint,
            action_stats_path=stats,
            action_normalization="quantile_rot",
            format_prompt_as_json=True,
            seed=7,
            num_steps=30,
            guidance=1.0,
            fps=20,
            raw_action_dim=10,
            action_chunk_size=16,
            http_400_on_error=True,
        )
        service = Service(settings)
        service.request_lock = threading.Lock()
        service.reasoner = Reasoner(service, libero=True)
        with ThreadingHTTPServer((args.host, args.port), native._ActionHandler) as http:
            http.service = service
            http.serve_forever()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmark", choices=("robolab", "liberopro"))
    parser.add_argument(
        "--checkpoint", type=Path, required=True, help="local Hugging Face checkpoint directory"
    )
    parser.add_argument(
        "--action-stats", type=Path, help="override the LIBERO normalization file bundled with Cosmos"
    )
    parser.add_argument("--max-batch-size", type=int, default=10, help="maximum DROID samples per forward")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    args.checkpoint = args.checkpoint.resolve()
    if not args.checkpoint.is_dir() or args.max_batch_size < 1:
        parser.error("A checkpoint directory and positive batch size are required")
    if args.benchmark == "robolab":
        serve_robolab(args)
    else:
        serve_libero(args)


if __name__ == "__main__":
    main()
