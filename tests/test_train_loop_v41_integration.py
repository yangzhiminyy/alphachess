from __future__ import annotations

import json
import os
import tempfile
import unittest
from unittest.mock import patch

from xq import train_loop
from xq.model_io import load_checkpoint, save_checkpoint
from xq.nn import XQNetV4, state_to_planes_v4
from xq.state import GameState


class PersistentCandidateIntegrationTests(unittest.TestCase):
	def setUp(self):
		train_loop._global_status = train_loop.TrainLoopStatus(running=True)
		train_loop._stop_requested = False

	@staticmethod
	def _game(marker: int = 0):
		state = GameState()
		state.setup_starting_position()
		planes = state_to_planes_v4(state)
		planes[18] = [float(marker) / 10.0] * 90
		return {
			"records": [{"planes": planes, "pi": {9: 1.0}, "z": 1.0}],
			"result": 1,
			"result_cause": "checkmate",
			"moves": [],
			"network_version": "v4",
		}

	@staticmethod
	def _config(directory: str, arena_interval_batches: int) -> train_loop.TrainLoopConfig:
		model_dir = os.path.join(directory, "models")
		return train_loop.TrainLoopConfig(
			games_per_batch=1,
			sims_per_move=0,
			max_moves=2,
			selfplay_workers=1,
			selfplay_backend="thread",
			train_epochs=1,
			train_batch_size=8,
			train_warmup_steps=0,
			train_decay_steps=20,
			validation_fraction=0.0,
			mirror_probability=0.0,
			network_version="v4",
			model_path=os.path.join(model_dir, "latest.pt"),
			data_dir=os.path.join(directory, "data"),
			bootstrap_model_path=None,
			use_nn=False,
			replay_window_files=10,
			replay_max_samples=32,
			replay_max_positions_per_game=4,
			arena_games=2,
			arena_sims=1,
			arena_interval_batches=arena_interval_batches,
			arena_workers=1,
			warmup_generations=0,
			generation_dir=os.path.join(model_dir, "generations"),
			arena_history_path=os.path.join(model_dir, "arena_history.jsonl"),
			run_manifest_path=os.path.join(model_dir, "run_manifest.json"),
			rejected_dir=os.path.join(model_dir, "rejected"),
			device="cpu",
		)

	@staticmethod
	def _create_champion(config: train_loop.TrainLoopConfig, generation: int = 4) -> None:
		os.makedirs(os.path.dirname(config.model_path), exist_ok=True)
		save_checkpoint(
			config.model_path,
			XQNetV4(channels=4, num_blocks=0, policy_channels=2, policy_hidden=8),
			"v4",
			generation=generation,
		)

	@staticmethod
	def _prepare(config: train_loop.TrainLoopConfig) -> None:
		train_loop.prepare_train_loop(config)
		train_loop._global_status.learner_state = {"run_id": "integration-run"}

	def test_deferred_arena_keeps_champion_and_format_five_candidate(self):
		with tempfile.TemporaryDirectory() as directory:
			config = self._config(directory, arena_interval_batches=3)
			self._create_champion(config)
			self._prepare(config)
			champion_hash = train_loop.file_sha256(config.model_path)
			with (
				patch("xq.train_loop.iter_self_play_games", return_value=iter([self._game()])),
				patch("scripts.arena.arena") as arena_mock,
			):
				self.assertTrue(train_loop.train_loop_iteration(config), train_loop.get_status().error)
			arena_mock.assert_not_called()

			self.assertEqual(train_loop.file_sha256(config.model_path), champion_hash)
			candidate_path = train_loop._candidate_path(config.model_path)
			self.assertTrue(os.path.isfile(candidate_path))
			candidate = load_checkpoint(candidate_path, "cpu", expected_network_version="v4")
			self.assertEqual(candidate.format_version, 5)
			self.assertIsNotNone(candidate.optimizer_state_dict)
			self.assertIsNotNone(candidate.scheduler_state_dict)
			self.assertEqual(candidate.trainer_state["candidate_batches"], 1)
			self.assertGreater(candidate.trainer_state["global_step"], 0)
			self.assertEqual(train_loop.get_status().arena_decision["decision"], "pending")

	def test_second_iteration_restores_candidate_and_continues_steps_and_batches(self):
		with tempfile.TemporaryDirectory() as directory:
			config = self._config(directory, arena_interval_batches=3)
			self._create_champion(config)
			self._prepare(config)
			champion_hash = train_loop.file_sha256(config.model_path)
			calls = 0

			def fake_selfplay(*_args, **_kwargs):
				nonlocal calls
				calls += 1
				return iter([self._game(calls)])

			with patch("xq.train_loop.iter_self_play_games", side_effect=fake_selfplay):
				self.assertTrue(train_loop.train_loop_iteration(config), train_loop.get_status().error)
				first = load_checkpoint(train_loop._candidate_path(config.model_path), "cpu", "v4")
				first_step = int(first.trainer_state["global_step"])
				first_id = first.trainer_state["candidate_id"]
				self.assertEqual(first.trainer_state["candidate_batches"], 1)

				self.assertTrue(train_loop.train_loop_iteration(config), train_loop.get_status().error)

			second = load_checkpoint(train_loop._candidate_path(config.model_path), "cpu", "v4")
			self.assertEqual(second.trainer_state["candidate_id"], first_id)
			self.assertEqual(second.trainer_state["candidate_batches"], 2)
			self.assertGreater(int(second.trainer_state["global_step"]), first_step)
			self.assertEqual(train_loop.get_status().learner_state["resume_reason"], "restored")
			self.assertEqual(train_loop.file_sha256(config.model_path), champion_hash)

	def test_rejected_candidate_is_removed_from_working_path_and_uniquely_archived(self):
		with tempfile.TemporaryDirectory() as directory:
			config = self._config(directory, arena_interval_batches=1)
			self._create_champion(config)
			self._prepare(config)
			champion_hash = train_loop.file_sha256(config.model_path)
			arena_result = {
				"n_games": 2,
				"wins": 0,
				"draws": 0,
				"losses": 2,
				"win_rate": 0.0,
				"games": [],
			}
			with (
				patch("xq.train_loop.iter_self_play_games", return_value=iter([self._game()])),
				patch("scripts.arena.arena", return_value=arena_result),
			):
				self.assertTrue(train_loop.train_loop_iteration(config), train_loop.get_status().error)

			candidate_path = train_loop._candidate_path(config.model_path)
			self.assertFalse(os.path.exists(candidate_path))
			self.assertEqual(train_loop.file_sha256(config.model_path), champion_hash)
			archives = sorted(
				os.path.join(config.rejected_dir, name)
				for name in os.listdir(config.rejected_dir)
				if name.endswith(".pt")
			)
			self.assertEqual(len(archives), 1)
			self.assertIn("arena-rejected", os.path.basename(archives[0]))
			self.assertTrue(os.path.isfile(f"{archives[0]}.json"))
			archived = load_checkpoint(archives[0], "cpu", "v4")
			self.assertEqual(archived.format_version, 5)
			self.assertEqual(archived.trainer_state["candidate_batches"], 1)
			self.assertFalse(train_loop.get_status().promoted)
			self.assertEqual(train_loop.get_status().arena_decision["decision"], "reject")

	def test_sequential_arena_progress_is_persisted_then_marked_complete(self):
		with tempfile.TemporaryDirectory() as directory:
			config = self._config(directory, arena_interval_batches=1)
			config.arena_games = 4
			config.arena_checkpoints = (2, 4)
			config.arena_accept_thresholds = (0.75, 0.55)
			config.arena_reject_thresholds = (0.25, 0.55)
			self._create_champion(config)
			self._prepare(config)

			def fake_sequential_arena(**kwargs):
				kwargs["checkpoint_callback"]({
					"n_games": 2,
					"games": [],
					"gate": {"decision": "continue", "games": 2},
					"decision": "continue",
				})
				return {
					"n_games": 4,
					"wins": 0,
					"draws": 4,
					"losses": 0,
					"win_rate": 0.5,
					"games": [],
					"gate": {
						"decision": "reject",
						"reason": "final_evidence_insufficient",
						"games": 4,
					},
					"decision": "reject",
					"opening_suite_version": "test-v1",
					"opening_suite_hash": "opening-hash",
				}

			with (
				patch("xq.train_loop.iter_self_play_games", return_value=iter([self._game()])),
				patch("scripts.arena.sequential_arena", side_effect=fake_sequential_arena),
			):
				self.assertTrue(train_loop.train_loop_iteration(config), train_loop.get_status().error)

			progress_path = train_loop.get_status().learner_state["arena_progress_path"]
			with open(progress_path, encoding="utf-8") as source:
				progress = json.load(source)
			self.assertTrue(progress["completed"])
			self.assertEqual(progress["decision"]["decision"], "reject")
			self.assertEqual(
				progress["history_decision_id"],
				train_loop.get_status().last_arena_result["decision_id"],
			)


if __name__ == "__main__":
	unittest.main()
