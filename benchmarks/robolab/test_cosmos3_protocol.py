"""Check batch recovery and slot identities without launching RoboLab."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.robolab.cosmos3_protocol import batch_directory, collect_batch_results, recorded_batches
from benchmarks.robolab.score import load_run, load_tasks


class CorrectedRunProtocolTest(unittest.TestCase):
    def test_recorded_layout_covers_the_full_benchmark(self):
        batches = recorded_batches(load_tasks())
        self.assertEqual(sum(size for _, _, size in batches), 1200)
        self.assertEqual(sum(size == 8 for _, _, size in batches), 103)
        self.assertEqual(sum(size == 2 for _, _, size in batches), 188)

    def test_interrupted_batch_is_recovered_at_its_recorded_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            raw = batch_directory(output, 2, 8) / "episode_results.jsonl"
            raw.parent.mkdir(parents=True)
            row = dict(task_name="task", env_name="task", instruction_type="default",
                       run=0, env_id=1, episode=1, success=True)
            raw.write_text(json.dumps(row) + "\n")
            batches = [("task", 2, 8)]
            merged = collect_batch_results(output, batches, {})
            self.assertEqual(merged, {("task", 3): True})
            self.assertEqual(merged, load_run(output, {"task": "simple"}))
            before = (output / "episode_results.jsonl").read_bytes()
            self.assertEqual(collect_batch_results(output, batches, merged), merged)
            self.assertEqual((output / "episode_results.jsonl").read_bytes(), before)
            self.assertEqual(json.loads(raw.read_text()), row)
            raw.write_text(json.dumps(dict(row, success=False)) + "\n")
            with self.assertRaises(ValueError):
                collect_batch_results(output, batches, merged)
