from __future__ import annotations

import os
import tempfile
import unittest

import xq.train_loop as train_loop


class V41ConfigurationTests(unittest.TestCase):
	def test_default_configuration_is_safe_and_valid(self):
		config = train_loop.TrainLoopConfig()
		train_loop.validate_train_loop_config(config)
		self.assertNotEqual(os.path.normcase(config.model_path), os.path.normcase(config.bootstrap_model_path))
		self.assertEqual(config.selfplay_backend, "auto")
		self.assertEqual(config.arena_checkpoints, (16, 32, 96))

	def test_invalid_backend_and_replay_mix_are_rejected(self):
		with self.assertRaisesRegex(ValueError, "selfplay_backend"):
			train_loop.validate_train_loop_config(train_loop.TrainLoopConfig(selfplay_backend="fork"))
		with self.assertRaisesRegex(ValueError, "must be positive"):
			train_loop.validate_train_loop_config(train_loop.TrainLoopConfig(
				decisive_replay_fraction=0.0,
				repetition_replay_fraction=0.0,
				move_limit_replay_fraction=0.0,
				other_draw_replay_fraction=0.0,
			))

	def test_same_bootstrap_and_target_are_rejected(self):
		with self.assertRaisesRegex(ValueError, "must be different"):
			train_loop.validate_train_loop_config(train_loop.TrainLoopConfig(
				model_path="models/same.pt",
				bootstrap_model_path="models/same.pt",
			))

	def test_status_serializes_new_observability_fields(self):
		status = train_loop.TrainLoopStatus(
			effective_selfplay_backend="process",
			train_metrics={"policy_loss": 1.0},
			validation_metrics={"policy_loss": 1.2},
			replay_raw_distribution={"decisive": 10},
			replay_sampled_distribution={"decisive": 4},
			arena_decision={"decision": "continue"},
		)
		payload = status.to_dict()
		self.assertEqual(payload["effective_selfplay_backend"], "process")
		self.assertEqual(payload["validation_metrics"]["policy_loss"], 1.2)
		self.assertEqual(payload["arena_decision"]["decision"], "continue")

	def test_manifest_is_appended_atomically(self):
		with tempfile.TemporaryDirectory() as directory:
			config = train_loop.TrainLoopConfig(
				model_path=os.path.join(directory, "model.pt"),
				bootstrap_model_path=os.path.join(directory, "bootstrap.pt"),
				generation_dir=os.path.join(directory, "generations"),
				arena_history_path=os.path.join(directory, "arena.jsonl"),
				run_manifest_path=os.path.join(directory, "manifest.json"),
				rejected_dir=os.path.join(directory, "rejected"),
			)
			first = train_loop.write_run_manifest(config)
			second = train_loop.write_run_manifest(config)
			self.assertNotEqual(first["run_id"], second["run_id"])
			with open(config.run_manifest_path, encoding="utf-8") as source:
				import json
				manifest = json.load(source)
			self.assertEqual(len(manifest["runs"]), 2)


if __name__ == "__main__":
	unittest.main()
