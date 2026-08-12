import json
import math
import os
import tempfile
import unittest
from unittest.mock import patch

import torch

from xq import constants as C
from xq.mcts import MCTS
from xq.nn import state_to_planes_v3, state_to_tensor
from xq.policy import move_index
from xq.selfplay import (
	SelfPlayConfig,
	append_jsonl_game,
	iter_self_play_games,
	self_play_game,
	temperature_distribution,
)
from xq.state import GameState


class TemperatureTests(unittest.TestCase):
	def test_temperature_is_a_single_normalized_transform(self):
		visits = {1: 0.6, 2: 0.3, 3: 0.1}
		adjusted = temperature_distribution(visits, 0.5)
		expected_sum = sum(value ** 2 for value in visits.values())
		self.assertAlmostEqual(sum(adjusted.values()), 1.0)
		for action, value in visits.items():
			self.assertAlmostEqual(adjusted[action], value ** 2 / expected_sum)
		self.assertEqual(visits, {1: 0.6, 2: 0.3, 3: 0.1})

	def test_zero_temperature_is_one_hot(self):
		self.assertEqual(temperature_distribution({1: 0.4, 2: 0.6}, 0.0), {1: 0.0, 2: 1.0})

	def test_lower_temperature_reduces_sampling_entropy(self):
		visits = {1: 0.6, 2: 0.3, 3: 0.1}
		def entropy(distribution):
			return -sum(value * math.log(value) for value in distribution.values() if value > 0)
		self.assertLess(
			entropy(temperature_distribution(visits, 0.25)),
			entropy(temperature_distribution(visits, 1.0)),
		)


class ObservationTests(unittest.TestCase):
	def test_direct_legacy_encoding_matches_row_major_reference(self):
		state = GameState()
		state.setup_starting_position()
		reference = torch.zeros((15, C.RANKS, C.FILES), dtype=torch.float32)
		for channel, plane in enumerate(state.to_planes()):
			for square, value in enumerate(plane):
				reference[channel, C.rank_of(square), C.file_of(square)] = float(value)
		self.assertTrue(torch.equal(state_to_tensor(state), reference))

	def test_v3_observation_distinguishes_repetition_history(self):
		state = GameState()
		state.setup_starting_position()
		first = state_to_planes_v3(state)
		state.history.append(state.zkey)
		second = state_to_planes_v3(state)
		self.assertEqual(len(first), 18)
		self.assertNotEqual(first[15], second[15])


class AdjudicationTests(unittest.TestCase):
	def test_stalemate_is_a_loss_for_side_to_move(self):
		state = GameState()
		state.setup_starting_position()
		with patch.object(state, "generate_legal_moves", return_value=[]), patch.object(
			state, "is_in_check", return_value=False
		):
			result, cause = state.adjudicate_result_with_cause()
		self.assertEqual(result, "black_win")
		self.assertEqual(cause, "stalemate")


class SearchReuseTests(unittest.TestCase):
	def test_expansion_generates_legal_moves_once_and_keeps_moves(self):
		state = GameState()
		state.setup_starting_position()
		legal = state.generate_legal_moves()
		priors = {move_index(move.from_sq, move.to_sq): 1.0 for move in legal}
		with patch.object(state, "generate_legal_moves", wraps=state.generate_legal_moves) as generate:
			root = MCTS(dirichlet_frac=0.0).run(state, lambda _state: (priors, 0.0), num_simulations=0)
		self.assertEqual(generate.call_count, 1)
		self.assertEqual(set(root.edges), set(root.moves))
		self.assertAlmostEqual(sum(edge.P for edge in root.edges.values()), 1.0)

	def test_zero_probability_legal_moves_remain_in_search_support(self):
		state = GameState()
		state.setup_starting_position()
		legal = state.generate_legal_moves()
		chosen = move_index(legal[0].from_sq, legal[0].to_sq)

		def sparse_policy(_state, _legal_actions):
			return {chosen: 1.0}, 0.0

		sparse_policy.accepts_legal_actions = True
		root = MCTS(dirichlet_frac=0.0).run(
			state,
			sparse_policy,
			num_simulations=0,
			add_root_noise=False,
		)
		expected = {move_index(move.from_sq, move.to_sq) for move in legal}
		self.assertEqual(set(root.edges), expected)
		self.assertEqual(root.edges[chosen].P, 1.0)
		self.assertTrue(all(root.edges[action].P == 0.0 for action in expected - {chosen}))

	def test_selected_child_can_be_reused_as_next_root(self):
		state = GameState()
		state.setup_starting_position()
		mcts = MCTS(dirichlet_frac=0.0)
		policy = lambda _state: ([1.0] * (C.NUM_SQUARES * C.NUM_SQUARES), 0.0)
		root = mcts.run(state, policy, num_simulations=2)
		action = max(root.edges, key=lambda key: root.edges[key].N)
		state.apply_move(root.moves[action])
		child = root.children[action]
		reused = mcts.run(state, policy, num_simulations=1, root=child)
		self.assertIs(reused, child)
		self.assertIsNone(reused.parent)


class ConcurrentGameTests(unittest.TestCase):
	def test_selfplay_records_complete_legal_action_support(self):
		game = self_play_game(SelfPlayConfig(sims=1, max_moves=1, network_version="v4"))
		self.assertEqual(len(game["records"]), 1)
		record = game["records"][0]
		self.assertEqual(set(record["legal_actions"]), {int(action) for action in record["pi"]})
		self.assertGreater(len(record["legal_actions"]), 1)

	def test_stop_callback_aborts_before_search(self):
		game = self_play_game(SelfPlayConfig(should_stop=lambda: True))
		self.assertTrue(game["aborted"])
		self.assertEqual(game["result_cause"], "stopped")
		self.assertEqual(game["records"], [])

	def test_completed_games_have_stable_ids_and_can_be_flushed_individually(self):
		def fake_game(_config, policy_fn=None):
			return {"records": [], "result": 0, "result_cause": "move_limit", "moves": []}

		with patch("xq.selfplay.self_play_game", side_effect=fake_game):
			games = list(iter_self_play_games(SelfPlayConfig(), 4, workers=4))
		self.assertEqual({game["game_id"] for game in games}, {0, 1, 2, 3})
		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "games.jsonl")
			for game in games:
				append_jsonl_game(path, game)
			with open(path, encoding="utf-8") as replay_file:
				persisted = [json.loads(line) for line in replay_file if line.strip()]
		self.assertEqual(len(persisted), 4)
		self.assertEqual({game["game_id"] for game in persisted}, {0, 1, 2, 3})

	def test_append_discards_an_incomplete_crash_tail(self):
		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "games.jsonl")
			append_jsonl_game(path, {"game_id": 1, "records": []})
			with open(path, "ab") as replay_file:
				replay_file.write(b'{"game_id": 999')
			append_jsonl_game(path, {"game_id": 2, "records": []})
			with open(path, encoding="utf-8") as replay_file:
				persisted = [json.loads(line) for line in replay_file if line.strip()]
		self.assertEqual([game["game_id"] for game in persisted], [1, 2])


if __name__ == "__main__":
	unittest.main()
