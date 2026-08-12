from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

import xq.train_loop as train_loop
from xq.model_io import (
	load_checkpoint,
	migrate_checkpoint_to_v4,
	save_checkpoint,
)
from xq.nn import XQNetV3, XQNetV4, state_to_planes_v4, state_to_tensor
from xq.state import GameState
from xq.train_loop import (
	append_arena_history,
	apply_promotion_decision,
	balanced_replay_indices,
	load_replay_records,
)


class V4ObservationTests(unittest.TestCase):
	def test_v4_has_progress_planes_that_change_with_history(self):
		state = GameState()
		state.setup_starting_position()
		initial = state_to_planes_v4(state)
		progressed = state.clone()
		progressed.history.extend([progressed.zkey] * 15)
		progressed.history_capture.extend([False] * 15)
		later = state_to_planes_v4(progressed)
		self.assertEqual(len(initial), 20)
		self.assertNotEqual(initial[18], later[18])
		self.assertNotEqual(initial[19], later[19])

	def test_v4_network_shape(self):
		policy, value = XQNetV4()(torch.zeros((2, 20, 10, 9)))
		self.assertEqual(tuple(policy.shape), (2, 8100))
		self.assertEqual(tuple(value.shape), (2,))


class V4MigrationTests(unittest.TestCase):
	def test_migrated_v4_is_prediction_equivalent_and_source_is_unchanged(self):
		with tempfile.TemporaryDirectory() as directory:
			source_path = os.path.join(directory, "v3.pt")
			target_path = os.path.join(directory, "v4.pt")
			source_model = XQNetV3().eval()
			save_checkpoint(source_path, source_model, "v3", generation=23)
			source_size = os.path.getsize(source_path)
			metadata = migrate_checkpoint_to_v4(source_path, target_path)
			self.assertEqual(metadata["network_version"], "v4")
			self.assertEqual(metadata["generation"], 0)
			self.assertEqual(os.path.getsize(source_path), source_size)
			loaded_v3 = load_checkpoint(source_path).model.eval()
			loaded_v4 = load_checkpoint(target_path).model.eval()
			state = GameState()
			state.setup_starting_position()
			with torch.inference_mode():
				p3, value3 = loaded_v3(state_to_tensor(state, network_version="v3").unsqueeze(0))
				v4_input = state_to_tensor(state, network_version="v4").unsqueeze(0)
				v4_input[:, 18:] = torch.rand_like(v4_input[:, 18:])
				p4, value4 = loaded_v4(v4_input)
			self.assertTrue(torch.equal(p3, p4))
			self.assertTrue(torch.equal(value3, value4))

	def test_migration_will_not_overwrite_existing_target(self):
		with tempfile.TemporaryDirectory() as directory:
			source = os.path.join(directory, "v3.pt")
			target = os.path.join(directory, "v4.pt")
			save_checkpoint(source, XQNetV3(), "v3", generation=1)
			with open(target, "wb") as output:
				output.write(b"existing")
			with self.assertRaises(FileExistsError):
				migrate_checkpoint_to_v4(source, target)

	def test_migration_preserves_custom_v3_topology(self):
		with tempfile.TemporaryDirectory() as directory:
			source = os.path.join(directory, "v3.pt")
			target = os.path.join(directory, "v4.pt")
			save_checkpoint(
				source,
				XQNetV3(channels=16, num_blocks=1, policy_channels=4, policy_hidden=32),
				"v3",
				generation=5,
			)
			migrate_checkpoint_to_v4(source, target)
			loaded = load_checkpoint(target)
			self.assertEqual(loaded.model_config["in_channels"], 20)
			self.assertEqual(loaded.model_config["channels"], 16)
			self.assertEqual(loaded.model_config["num_blocks"], 1)


class BalancedReplayTests(unittest.TestCase):
	def test_exact_balanced_quota_is_deterministic(self):
		records = [{"z": 0.0}] * 80 + [{"z": 1.0}] * 20
		first = balanced_replay_indices(records, 0.5, seed=7)
		second = balanced_replay_indices(records, 0.5, seed=7)
		self.assertEqual(first, second)
		self.assertEqual(sum(records[index]["z"] != 0 for index in first), 50)
		self.assertEqual(sum(records[index]["z"] == 0 for index in first), 50)

	def test_one_class_fallback(self):
		draws = [{"z": 0.0}] * 3
		indices = balanced_replay_indices(draws, 0.5, seed=1, num_samples=10)
		self.assertEqual(len(indices), 10)
		self.assertTrue(all(draws[index]["z"] == 0 for index in indices))

	def test_v4_replay_requires_twenty_planes(self):
		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "v4.jsonl")
			with open(path, "w", encoding="utf-8") as replay_file:
				replay_file.write(json.dumps({
					"network_version": "v4",
					"records": [{"planes": [[0.0] * 90 for _ in range(18)]}],
				}) + "\n")
			with self.assertRaisesRegex(ValueError, "expected 20 observation planes"):
				load_replay_records(directory, 10, 100, "v4")


class AuditPersistenceTests(unittest.TestCase):
	def test_promotion_retains_generation_snapshot(self):
		with tempfile.TemporaryDirectory() as directory:
			candidate = os.path.join(directory, "latest.candidate.pt")
			champion = os.path.join(directory, "latest.pt")
			snapshot = os.path.join(directory, "generations", "generation_0004.pt")
			with open(candidate, "wb") as output:
				output.write(b"generation-four")
			apply_promotion_decision(candidate, champion, True, snapshot)
			with open(champion, "rb") as source:
				self.assertEqual(source.read(), b"generation-four")
			with open(snapshot, "rb") as source:
				self.assertEqual(source.read(), b"generation-four")

	def test_arena_history_appends_durable_records(self):
		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "arena", "history.jsonl")
			append_arena_history(path, {"candidate_generation": 1, "promoted": True})
			append_arena_history(path, {"candidate_generation": 2, "promoted": False})
			with open(path, encoding="utf-8") as source:
				records = [json.loads(line) for line in source if line.strip()]
			self.assertEqual([record["candidate_generation"] for record in records], [1, 2])

	def test_last_arena_evidence_survives_the_next_selfplay_phase(self):
		with tempfile.TemporaryDirectory() as directory:
			champion = os.path.join(directory, "latest.pt")
			save_checkpoint(champion, XQNetV4(), "v4", generation=3)
			last_arena = {"candidate_generation": 3, "score": 0.6, "promoted": True}
			train_loop._global_status = train_loop.TrainLoopStatus(
				running=True,
				candidate_score=0.6,
				promoted=True,
				last_arena_result=last_arena,
			)
			train_loop._stop_requested = False
			config = train_loop.TrainLoopConfig(
				games_per_batch=1,
				model_path=champion,
				data_dir=os.path.join(directory, "data"),
				bootstrap_model_path=None,
				generation_dir=os.path.join(directory, "generations"),
				arena_history_path=os.path.join(directory, "arena.jsonl"),
				device="cpu",
			)
			with patch("xq.train_loop.iter_self_play_games", side_effect=RuntimeError("stop after status check")):
				self.assertFalse(train_loop.train_loop_iteration(config))
			status = train_loop.get_status()
			self.assertEqual(status.last_arena_result, last_arena)
			self.assertEqual(status.candidate_score, 0.6)
			self.assertTrue(status.promoted)


class V4LoopIntegrationTests(unittest.TestCase):
	def setUp(self):
		train_loop._global_status = train_loop.TrainLoopStatus(running=True)
		train_loop._stop_requested = False

	def test_v3_bootstrap_balanced_training_and_generation_snapshots(self):
		with tempfile.TemporaryDirectory() as directory:
			v3_path = os.path.join(directory, "v3", "latest.pt")
			os.makedirs(os.path.dirname(v3_path), exist_ok=True)
			save_checkpoint(v3_path, XQNetV3(), "v3", generation=12)
			state = GameState()
			state.setup_starting_position()
			planes = state_to_planes_v4(state)
			records = [
				{"planes": planes, "pi": {0: 1.0}, "z": value}
				for value in (0.0, 0.0, 1.0, -1.0)
			]
			game = {
				"records": records,
				"result": 1,
				"result_cause": "checkmate",
				"moves": [],
				"network_version": "v4",
			}
			model_path = os.path.join(directory, "v4", "latest.pt")
			generation_dir = os.path.join(directory, "v4", "generations")
			config = train_loop.TrainLoopConfig(
				games_per_batch=1,
				train_epochs=1,
				train_batch_size=4,
				network_version="v4",
				model_path=model_path,
				data_dir=os.path.join(directory, "data"),
				bootstrap_model_path=v3_path,
				decisive_replay_fraction=0.5,
				validation_fraction=0.0,
				arena_games=0,
				warmup_generations=0,
				generation_dir=generation_dir,
				arena_history_path=os.path.join(directory, "v4", "arena_history.jsonl"),
				device="cpu",
			)
			with patch("xq.train_loop.iter_self_play_games", return_value=iter([game])):
				self.assertTrue(train_loop.train_loop_iteration(config))
			self.assertEqual(load_checkpoint(model_path).generation, 1)
			self.assertTrue(os.path.exists(os.path.join(generation_dir, "generation_0000.pt")))
			self.assertTrue(os.path.exists(os.path.join(generation_dir, "generation_0001.pt")))
			status = train_loop.get_status()
			self.assertEqual(status.replay_decisive_samples, 2)
			self.assertEqual(status.replay_draw_samples, 2)
			self.assertTrue(status.promoted)

	def test_rejected_arena_decision_is_structured_and_durable(self):
		with tempfile.TemporaryDirectory() as directory:
			model_path = os.path.join(directory, "models", "latest.pt")
			os.makedirs(os.path.dirname(model_path), exist_ok=True)
			save_checkpoint(
				model_path,
				XQNetV4(channels=8, num_blocks=0, policy_channels=2, policy_hidden=8),
				"v4",
				generation=4,
			)
			state = GameState()
			state.setup_starting_position()
			game = {
				"records": [{"planes": state_to_planes_v4(state), "pi": {0: 1.0}, "z": 0.0}],
				"result": 0,
				"result_cause": "move_limit",
				"moves": [],
				"network_version": "v4",
			}
			history_path = os.path.join(directory, "models", "arena_history.jsonl")
			config = train_loop.TrainLoopConfig(
				games_per_batch=1,
				train_epochs=1,
				train_batch_size=1,
				model_path=model_path,
				data_dir=os.path.join(directory, "data"),
				bootstrap_model_path=None,
				arena_games=2,
				arena_interval_batches=1,
				validation_fraction=0.0,
				warmup_generations=0,
				generation_dir=os.path.join(directory, "models", "generations"),
				arena_history_path=history_path,
				rejected_dir=os.path.join(directory, "models", "rejected"),
				device="cpu",
			)
			arena_result = {
				"n_games": 2,
				"wins": 0,
				"draws": 1,
				"losses": 1,
				"win_rate": 0.25,
			}
			with (
				patch("xq.train_loop.iter_self_play_games", return_value=iter([game])),
				patch("scripts.arena.arena", return_value=arena_result),
			):
				self.assertTrue(train_loop.train_loop_iteration(config))
			with open(history_path, encoding="utf-8") as source:
				record = json.loads(source.readline())
			self.assertEqual(record["champion_generation"], 4)
			self.assertEqual(record["candidate_generation"], 5)
			self.assertEqual((record["wins"], record["draws"], record["losses"]), (0, 1, 1))
			self.assertEqual(record["score"], 0.25)
			self.assertFalse(record["promoted"])
			self.assertIsNone(record["generation_snapshot"])
			self.assertEqual(train_loop.get_status().last_arena_result, record)
			self.assertEqual(load_checkpoint(model_path).generation, 4)
			self.assertFalse(os.path.exists(train_loop._candidate_path(model_path)))
			rejected = [
				name for name in os.listdir(config.rejected_dir) if name.endswith(".pt")
			]
			self.assertEqual(len(rejected), 1)


class V4EntryPointTests(unittest.TestCase):
	def test_api_training_defaults_are_isolated_for_v4(self):
		from api.server import TrainLoopBody

		body = TrainLoopBody()
		self.assertEqual(body.network_version, "v4")
		self.assertEqual(body.model_path, "models/v4_1/latest.pt")
		self.assertEqual(body.data_dir, "data/selfplay_v4_1")
		self.assertEqual(body.bootstrap_model_path, "models/v4/latest.pt")
		self.assertEqual(body.selfplay_backend, "auto")
		self.assertEqual(body.train_epochs, 1)
		self.assertEqual(body.train_lr, 3e-4)
		self.assertEqual(body.replay_window_files, 50)
		self.assertEqual(body.replay_max_samples, 80000)
		self.assertEqual(body.decisive_replay_fraction, 0.4)
		self.assertEqual(body.move_limit_value_weight, 0.05)
		self.assertEqual(body.arena_interval_batches, 4)
		self.assertEqual(body.device, "cuda")
		self.assertIsNone(body.arena_games)
		self.assertEqual(train_loop.resolve_arena_games(body.network_version, body.arena_games), 96)
		self.assertEqual(train_loop.resolve_arena_games("v3", None), 4)
		self.assertEqual(train_loop.resolve_arena_games("legacy", None), 4)
		self.assertEqual(train_loop.resolve_arena_games("v4", 6), 6)

	def test_api_loader_accepts_wrapped_v4_checkpoint(self):
		from api.server import _load_model, model_info

		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "v4.pt")
			save_checkpoint(path, XQNetV4(), "v4", generation=2)
			model, version = _load_model(path)
			self.assertIsNotNone(model)
			self.assertEqual(version, "v4")
			info = model_info(path)
			self.assertEqual(info["network_version"], "v4")
			self.assertEqual(info["architecture"]["in_channels"], 20)
			self.assertEqual(info["architecture"]["policy_channels"], 16)


if __name__ == "__main__":
	unittest.main()
