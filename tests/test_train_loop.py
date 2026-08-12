from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import xq.train_loop as train_loop
from xq.model_io import save_checkpoint
from xq.nn import XQNetV3


def write_replay(path: str, values) -> None:
	with open(path, "w", encoding="utf-8") as replay_file:
		game = {"records": [{"marker": value} for value in values]}
		replay_file.write(json.dumps(game) + "\n")


class ReplayWindowTests(unittest.TestCase):
	def test_newest_files_and_samples_are_preferred(self):
		with tempfile.TemporaryDirectory() as directory:
			paths = [os.path.join(directory, f"sp_{index}.jsonl") for index in range(3)]
			for index, path in enumerate(paths):
				write_replay(path, [index * 10, index * 10 + 1])
				os.utime(path, (100 + index, 100 + index))
			records = train_loop.load_replay_records(directory, max_files=2, max_samples=3)
			self.assertEqual([record["marker"] for record in records], [11, 20, 21])

	def test_zero_limits_disable_replay(self):
		with tempfile.TemporaryDirectory() as directory:
			write_replay(os.path.join(directory, "sp.jsonl"), [1])
			self.assertEqual(train_loop.load_replay_records(directory, 0, 100), [])
			self.assertEqual(train_loop.load_replay_records(directory, 10, 0), [])

	def test_v3_replay_rejects_legacy_or_missing_metadata(self):
		with tempfile.TemporaryDirectory() as directory:
			write_replay(os.path.join(directory, "legacy.jsonl"), [1])
			with self.assertRaisesRegex(ValueError, "network version is legacy, expected v3"):
				train_loop.load_replay_records(
					directory,
					max_files=10,
					max_samples=100,
					expected_network_version="v3",
				)

	def test_v3_replay_requires_eighteen_planes(self):
		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "v3.jsonl")
			with open(path, "w", encoding="utf-8") as replay_file:
				replay_file.write(json.dumps({
					"network_version": "v3",
					"records": [{"planes": [[0.0] * 90 for _ in range(15)]}],
				}) + "\n")
			with self.assertRaisesRegex(ValueError, "expected 18 observation planes"):
				train_loop.load_replay_records(directory, 10, 100, "v3")

	def test_incomplete_final_line_is_ignored_after_a_crash(self):
		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "legacy.jsonl")
			write_replay(path, [1])
			with open(path, "ab") as replay_file:
				replay_file.write(b'{"records": [')
			records = train_loop.load_replay_records(directory, 10, 100)
			self.assertEqual([record["marker"] for record in records], [1])


class PromotionTests(unittest.TestCase):
	def test_bootstrap_and_disabled_arena_promote(self):
		self.assertTrue(train_loop.should_promote(None, 0.55, champion_exists=False, arena_games=4))
		self.assertTrue(train_loop.should_promote(None, 0.55, champion_exists=True, arena_games=0))

	def test_arena_threshold_accepts_and_rejects(self):
		self.assertTrue(train_loop.should_promote(0.55, 0.55, champion_exists=True, arena_games=4))
		self.assertFalse(train_loop.should_promote(0.54, 0.55, champion_exists=True, arena_games=4))

	def test_acceptance_atomically_replaces_champion(self):
		with tempfile.TemporaryDirectory() as directory:
			champion = os.path.join(directory, "latest.pt")
			candidate = os.path.join(directory, "latest.candidate.pt")
			with open(champion, "w", encoding="utf-8") as output:
				output.write("old")
			with open(candidate, "w", encoding="utf-8") as output:
				output.write("new")
			train_loop.apply_promotion_decision(candidate, champion, True)
			self.assertFalse(os.path.exists(candidate))
			with open(champion, encoding="utf-8") as promoted:
				self.assertEqual(promoted.read(), "new")

	def test_rejection_retains_both_checkpoints(self):
		with tempfile.TemporaryDirectory() as directory:
			champion = os.path.join(directory, "latest.pt")
			candidate = os.path.join(directory, "latest.candidate.pt")
			for path, value in ((champion, "old"), (candidate, "new")):
				with open(path, "w", encoding="utf-8") as output:
					output.write(value)
			train_loop.apply_promotion_decision(candidate, champion, False)
			self.assertTrue(os.path.exists(candidate))
			with open(champion, encoding="utf-8") as current:
				self.assertEqual(current.read(), "old")


class TrainingFailureTests(unittest.TestCase):
	def setUp(self):
		train_loop._global_status = train_loop.TrainLoopStatus(running=True)
		train_loop._stop_requested = False

	def test_self_play_failure_stops_iteration_and_sets_error(self):
		with tempfile.TemporaryDirectory() as directory:
			config = train_loop.TrainLoopConfig(
				data_dir=directory,
				games_per_batch=1,
				network_version="v3",
				bootstrap_model_path=None,
			)
			with patch("xq.train_loop.iter_self_play_games", side_effect=RuntimeError("self-play exploded")):
				keep_running = train_loop.train_loop_iteration(config)
			self.assertFalse(keep_running)
			self.assertFalse(train_loop.get_status().running)
			self.assertIn("self-play exploded", train_loop.get_status().error)

	def test_existing_champion_is_selected_for_neural_self_play(self):
		with tempfile.TemporaryDirectory() as directory:
			champion = os.path.join(directory, "latest.pt")
			save_checkpoint(champion, XQNetV3(), "v3", generation=2)
			seen = []

			def capture_config(
				config,
				n_games,
				policy_fn=None,
				workers=1,
				*,
				backend="thread",
				process_options=None,
				on_backend=None,
			):
				seen.append(config)
				self.assertEqual(backend, "auto")
				self.assertIsInstance(process_options, dict)
				self.assertIsNotNone(on_backend)
				return iter([{
					"records": [], "result": 0, "result_cause": "move_limit",
					"moves": [], "network_version": "v3",
				}])

			config = train_loop.TrainLoopConfig(
				data_dir=directory,
				model_path=champion,
				games_per_batch=1,
				device="cpu",
				network_version="v3",
				bootstrap_model_path=None,
			)
			with patch("xq.train_loop.iter_self_play_games", side_effect=capture_config):
				train_loop.train_loop_iteration(config)
			self.assertEqual(seen[0].engine, "mcts_nn")
			self.assertEqual(seen[0].model_path, champion)
			self.assertFalse(seen[0].allow_model_fallback)
			self.assertEqual(seen[0].device, "cpu")
			self.assertEqual(train_loop.get_status().active_device, "cpu")

	def test_missing_champion_uses_bootstrap_policy(self):
		with tempfile.TemporaryDirectory() as directory:
			seen = []

			def capture_config(
				config,
				n_games,
				policy_fn=None,
				workers=1,
				*,
				backend="thread",
				process_options=None,
				on_backend=None,
			):
				seen.append(config)
				self.assertEqual(backend, "auto")
				self.assertIsInstance(process_options, dict)
				self.assertIsNotNone(on_backend)
				return iter([{
					"records": [], "result": 0, "result_cause": "move_limit",
					"moves": [], "network_version": "v3",
				}])

			config = train_loop.TrainLoopConfig(
				data_dir=directory,
				model_path=os.path.join(directory, "missing.pt"),
				games_per_batch=1,
				network_version="v3",
				bootstrap_model_path=None,
			)
			with patch("xq.train_loop.iter_self_play_games", side_effect=capture_config):
				train_loop.train_loop_iteration(config)
			self.assertEqual(seen[0].engine, "mcts")
			self.assertIsNone(seen[0].model_path)


if __name__ == "__main__":
	unittest.main()
