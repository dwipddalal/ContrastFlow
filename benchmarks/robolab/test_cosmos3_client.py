"""CPU regression tests using RoboLab's Cosmos3 client and an in-memory policy."""

import unittest
from hashlib import sha256
from unittest.mock import Mock, patch

import numpy as np
import torch

from benchmarks.robolab.cosmos3_client import BatchedCosmos3Client


class SimulatorStateGuardTest(unittest.TestCase):
    def setUp(self):
        self.transport = Mock()
        self.transport.request.side_effect = self.policy_reply
        with patch.object(BatchedCosmos3Client, "_connect", return_value=self.transport):
            self.client = BatchedCosmos3Client("localhost", 8000, "task", lambda identity: None)
        self.client.begin_episode(0)
        self.client._image_h, self.client._image_w = 4, 8
        image = torch.zeros((3, 4, 8, 3), dtype=torch.uint8)
        self.joints = torch.zeros((3, 7))
        self.gripper = torch.zeros((3, 1))
        cameras = ("wrist_cam", "over_shoulder_left_camera", "over_shoulder_right_camera")
        self.obs = {
            "proprio_obs": {"arm_joint_pos": self.joints, "gripper_pos": self.gripper},
            "image_obs": {camera: image for camera in cameras},
        }

    @staticmethod
    def policy_reply(request):
        batch = request["batch"]
        # Distinct targets for each robot and each step make stale actions observable.
        chunks = []
        for item in batch:
            env_id = int(item["session_id"].rsplit("-", 1)[1])
            steps = env_id + np.arange(1, 33, dtype=np.float32) / 100
            chunks.append(np.repeat(steps[:, None], 8, axis=1))
        return {"actions": np.stack(chunks), "noise_seeds": [item["ceg/noise_seed"] for item in batch]}

    def step(self, *env_ids):
        return self.client.infer_batch(self.obs, "pick up the cup", env_ids=env_ids)

    def test_batch_offset_uses_the_global_episode_slot_for_noise(self):
        with patch.object(BatchedCosmos3Client, "_connect", return_value=self.transport):
            client = BatchedCosmos3Client("localhost", 8000, "task", lambda _: None, episode_offset=6)
        client._image_h, client._image_w = 4, 8
        client.begin_episode(0)
        client.infer_batch(self.obs, "pick up the cup", env_ids=[0, 1])
        seeds = [item["ceg/noise_seed"] for item in self.transport.request.call_args.args[0]["batch"]]
        expected = [int.from_bytes(sha256(f"0|task|{slot}|0".encode()).digest()[:4], "big") & 0x7FFFFFFF
                    for slot in (6, 7)]
        self.assertEqual(seeds, expected)

    def test_runaway_robot_holds_mid_chunk_and_stays_out_of_later_requests(self):
        first = self.step(2, 1)
        expected_hold = first[2]["action"].copy()
        first[2]["action"][:] = 99  # A caller cannot overwrite the saved command.
        self.joints[2, 6] = -1001
        second = self.step(2, 1)
        np.testing.assert_array_equal(second[2]["action"], expected_hold)
        self.assertNotEqual(second[1]["action"][0], first[1]["action"][0])
        self.joints[2, 6] = 0
        for _ in range(31):
            outputs = self.step(2, 1)
            np.testing.assert_array_equal(outputs[2]["action"], expected_hold)
        requests = [
            [item["session_id"] for item in call.args[0]["batch"]]
            for call in self.transport.request.call_args_list
        ]
        self.assertEqual(requests, [
            ["robolab-episode-0-env-2", "robolab-episode-0-env-1"],
            ["robolab-episode-0-env-1"],
        ])
        self.client.reset()
        self.client.begin_episode(1)
        self.joints[2, 0] = float("inf")
        held = self.client.infer(self.obs, "pick up the cup", env_id=2)
        np.testing.assert_array_equal(held["action"], np.zeros(8, dtype=np.float32))
        self.assertEqual(self.transport.request.call_count, 2)

    def test_invalid_first_step_holds_zeros_until_next_episode(self):
        self.joints[0, 0] = float("nan")
        self.gripper[1, 0] = float("inf")
        self.gripper[2, 0] = 1001
        for result in self.step(0, 1, 2).values():
            np.testing.assert_array_equal(result["action"], np.zeros(8, dtype=np.float32))
        self.transport.request.assert_not_called()
        self.client.reset()
        self.client.begin_episode(1)
        self.joints.fill_(-1000)
        self.gripper.fill_(1000)
        self.step(0, 1, 2)
        self.assertEqual(len(self.transport.request.call_args.args[0]["batch"]), 3)
