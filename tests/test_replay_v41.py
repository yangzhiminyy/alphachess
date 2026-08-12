from __future__ import annotations

import json
import os
import tempfile
import unittest

import torch

from xq import constants as C
from xq.nn import state_to_planes_v4
from xq.policy import move_index
from xq.replay import (
	ReplayGame,
	ReplaySampleRef,
	classify_game,
	load_replay_games,
	mirror_action,
	mirror_planes,
	mirror_sparse_policy,
	prepare_replay_samples,
	sample_game_stratified,
	select_complete_game_window,
	split_replay_games,
)
from xq.state import GameState


def _planes(marker: float = 0.0):
	planes = [[0.0] * C.NUM_SQUARES for _ in range(20)]
	planes[0][0] = marker
	return planes


def _record(marker: float = 0.0, value: float = 0.0):
	return {
		"planes": _planes(marker),
		"pi": {"9": 0.75, "18": 0.25, "27": 0.0},
		"z": value,
	}


def _game(game_id: str, result: int, cause: str, length: int) -> ReplayGame:
	return ReplayGame(
		game_id=game_id,
		source_path=f"{game_id}.jsonl",
		source_line=1,
		result=result,
		result_cause=cause,
		network_version="v4",
		replay_schema_version=2,
		records=tuple(_record(index, float(result)) for index in range(length)),
	)


class ReplayEnvelopeTests(unittest.TestCase):
	def test_loader_preserves_games_derives_ids_and_excludes_interrupted_data(self):
		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "sp.jsonl")
			payloads = [
				{
					"game_uid": "explicit-game",
					"network_version": "v4",
					"result": 1,
					"result_cause": "checkmate",
					"records": [_record(1, 1), _record(2, -1)],
				},
				{
					"game_id": 7,
					"network_version": "v4",
					"result": 0,
					"records": [_record(3)],
				},
				{
					"network_version": "v4",
					"result": 0,
					"result_cause": "stopped",
					"aborted": True,
					"records": [_record(4)],
				},
			]
			with open(path, "w", encoding="utf-8") as output:
				for payload in payloads:
					output.write(json.dumps(payload) + "\n")
			with open(path, "ab") as output:
				output.write(b'{"network_version":"v4","records":[')

			first = load_replay_games(directory, max_files=10, expected_network_version="v4")
			second = load_replay_games(directory, max_files=10, expected_network_version="v4")
			self.assertEqual(len(first), 2)
			self.assertEqual(first[0].game_id, "explicit-game")
			self.assertEqual(first[0].length, 2)
			self.assertEqual(first[0].result_cause, "checkmate")
			self.assertTrue(first[1].game_id.startswith("derived-"))
			self.assertEqual(first[1].result_cause, "legacy_draw")
			self.assertEqual([game.game_id for game in first], [game.game_id for game in second])

	def test_complete_window_never_slices_a_game(self):
		games = [_game("old", 1, "checkmate", 4), _game("middle", 0, "repetition", 3), _game("new", 0, "move_limit", 5)]
		self.assertEqual([game.game_id for game in select_complete_game_window(games, 8)], ["middle", "new"])
		# A single newest game is retained intact even when it is larger than the cap.
		self.assertEqual([game.game_id for game in select_complete_game_window(games, 2)], ["new"])

	def test_game_split_is_stable_and_never_splits_records(self):
		games = [_game(f"game-{index}", index % 2, "checkmate", index % 4 + 1) for index in range(40)]
		train, validation = split_replay_games(games, validation_fraction=0.25, validation_seed=19)
		train_ids = {game.game_id for game in train}
		validation_ids = {game.game_id for game in validation}
		self.assertFalse(train_ids.intersection(validation_ids))
		self.assertEqual(train_ids | validation_ids, {game.game_id for game in games})
		extended_train, extended_validation = split_replay_games(
			games + [_game("later", 0, "repetition", 2)], 0.25, 19
		)
		self.assertEqual(train_ids, {game.game_id for game in extended_train if game.game_id != "later"})
		self.assertEqual(validation_ids, {game.game_id for game in extended_validation if game.game_id != "later"})

	def test_legacy_games_are_train_only_unless_explicitly_enabled(self):
		legacy = ReplayGame(
			game_id="legacy",
			source_path="legacy.jsonl",
			source_line=1,
			result=0,
			result_cause="legacy_draw",
			network_version="v4",
			replay_schema_version=1,
			records=(_record(),),
		)
		train, validation = split_replay_games([legacy], 1.0, 3)
		self.assertEqual(train, [legacy])
		self.assertEqual(validation, [])
		train, validation = split_replay_games([legacy], 1.0, 3, allow_legacy_validation=True)
		self.assertEqual(train, [])
		self.assertEqual(validation, [legacy])


class GameAwareSamplingTests(unittest.TestCase):
	def test_cause_strata_caps_each_game_and_never_repeats_a_position(self):
		games = [
			_game("d1", 1, "checkmate", 5),
			_game("d2", -1, "king_capture", 5),
			_game("r1", 0, "repetition", 5),
			_game("r2", 0, "repetition", 5),
			_game("m1", 0, "move_limit", 5),
			_game("m2", 0, "move_limit", 5),
			_game("o1", 0, "legacy_draw", 5),
			_game("o2", 0, "legacy_draw", 5),
		]
		selection = sample_game_stratified(
			games,
			total_samples=16,
			max_positions_per_game=2,
			stratum_fractions={name: 0.25 for name in ("decisive", "repetition_draw", "move_limit_draw", "other_draw")},
			seed=11,
			mirror_probability=0.5,
		)
		pairs = [(ref.game_index, ref.record_index) for ref in selection.samples]
		self.assertEqual(len(pairs), 16)
		self.assertEqual(len(set(pairs)), 16)
		for game_index in range(len(games)):
			self.assertLessEqual(sum(index == game_index for index, _ply in pairs), 2)
		self.assertEqual(selection.sampled_position_counts, {
			"decisive": 4,
			"repetition_draw": 4,
			"move_limit_draw": 4,
			"other_draw": 4,
		})

	def test_sparse_stratum_is_redistributed_without_replacement(self):
		games = [
			_game("only-decisive", 1, "checkmate", 1),
			_game("draw-a", 0, "repetition", 5),
			_game("draw-b", 0, "move_limit", 5),
		]
		selection = sample_game_stratified(
			games,
			total_samples=8,
			max_positions_per_game=4,
			stratum_fractions={"decisive": 0.75, "repetition_draw": 0.15, "move_limit_draw": 0.10},
			seed=5,
		)
		pairs = [(ref.game_index, ref.record_index) for ref in selection.samples]
		self.assertEqual(len(pairs), 8)
		self.assertEqual(len(set(pairs)), 8)
		self.assertEqual(selection.sampled_position_counts["decisive"], 1)
		self.assertEqual(sum(selection.sampled_position_counts.values()), 8)
		self.assertEqual(classify_game(games[2]), "move_limit_draw")

	def test_preparation_reuses_sparse_tensors_and_downweights_move_limit(self):
		game = _game("limited", 0, "move_limit", 1)
		prepared = prepare_replay_samples(
			[game], [ReplaySampleRef(0, 0)], expected_channels=20, truncation_value_weight=0.05
		)[0]
		self.assertTrue(prepared.planes.is_contiguous())
		self.assertTrue(prepared.actions.is_contiguous())
		self.assertEqual(prepared.actions.tolist(), [9, 18, 27])
		self.assertAlmostEqual(float(prepared.probabilities.sum()), 1.0)
		self.assertEqual(float(prepared.probabilities[-1]), 0.0)
		self.assertAlmostEqual(float(prepared.value_weight), 0.05)


class MirrorAugmentationTests(unittest.TestCase):
	def test_mirror_is_an_exact_involution(self):
		state = GameState()
		state.setup_starting_position()
		planes = torch.tensor(state_to_planes_v4(state), dtype=torch.float32).reshape(20, 10, 9)
		self.assertTrue(torch.equal(mirror_planes(mirror_planes(planes)), planes))
		actions = torch.tensor([9, 18, 730], dtype=torch.long)
		probabilities = torch.tensor([0.5, 0.3, 0.2], dtype=torch.float32)
		mirrored_actions, mirrored_probabilities = mirror_sparse_policy(actions, probabilities)
		restored_actions, restored_probabilities = mirror_sparse_policy(mirrored_actions, mirrored_probabilities)
		self.assertEqual(restored_actions.tolist(), actions.tolist())
		self.assertTrue(torch.equal(restored_probabilities, probabilities))
		self.assertEqual(mirror_action(mirror_action(9)), 9)

	def test_mirrored_starting_move_is_legal_on_mirrored_board(self):
		state = GameState()
		state.setup_starting_position()
		original_action = move_index(0, 9)  # left rook advances one rank
		self.assertIn(original_action, [move_index(move.from_sq, move.to_sq) for move in state.generate_legal_moves()])
		mirrored_board = [0] * C.NUM_SQUARES
		for square, piece in enumerate(state.board):
			mirrored_board[(square // C.FILES) * C.FILES + (C.FILES - 1 - square % C.FILES)] = piece
		mirrored_state = GameState(mirrored_board, state.side_to_move)
		mirrored_legal = {move_index(move.from_sq, move.to_sq) for move in mirrored_state.generate_legal_moves()}
		self.assertIn(mirror_action(original_action), mirrored_legal)


if __name__ == "__main__":
	unittest.main()
