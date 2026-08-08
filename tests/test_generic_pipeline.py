from __future__ import annotations

import importlib.util
import unittest

from alphazero.mcts_generic import GenericMCTS
from scripts.self_play_generic import self_play_game_generic


class FakeObservation:
	def __init__(self, state):
		self.state = state

	def tolist(self):
		return [[self.state]]


class LinearGame:
	def __init__(self, terminal_value):
		self.terminal_value = terminal_value

	def get_initial_state(self):
		return 0

	def get_action_size(self):
		return 1

	def get_legal_actions(self, state):
		return [0] if state < 2 else []

	def get_next_state(self, state, action):
		if action != 0 or state >= 2:
			raise ValueError((state, action))
		return state + 1

	def get_game_result(self, state):
		return self.terminal_value if state >= 2 else None

	def get_current_player(self, state):
		return 1 if state % 2 == 0 else -1

	def state_to_tensor(self, state):
		return FakeObservation(state)


def only_action_policy(_state):
	return [1.0], 0.0


class GenericSelfPlayTests(unittest.TestCase):
	def test_absolute_result_and_per_player_labels(self):
		game = LinearGame(terminal_value=1.0)  # terminal player is red and won
		records, result = self_play_game_generic(
			game,
			GenericMCTS(game, dirichlet_frac=0.0),
			only_action_policy,
			num_simulations=2,
			max_moves=4,
		)
		self.assertEqual(result, 1)
		self.assertEqual([record["z"] for record in records], [1.0, -1.0])
		self.assertEqual(records[0]["planes"], [[0]])
		self.assertEqual(records[0]["pi"], {"0": 1.0})

	def test_move_limit_is_labeled_as_draw(self):
		game = LinearGame(terminal_value=None)
		records, result = self_play_game_generic(
			game,
			GenericMCTS(game, dirichlet_frac=0.0),
			only_action_policy,
			num_simulations=2,
			max_moves=1,
		)
		self.assertEqual(result, 0)
		self.assertEqual([record["z"] for record in records], [0.0])


@unittest.skipUnless(
	importlib.util.find_spec("numpy") is not None and importlib.util.find_spec("torch") is not None,
	"NumPy and PyTorch are required for tensor pipeline tests",
)
class GenericTrainingConversionTests(unittest.TestCase):
	def setUp(self):
		from xq.game_adapter import XiangqiGame

		self.game = XiangqiGame()

	def test_flattened_legacy_planes_are_reshaped(self):
		from scripts.train_generic import records_to_samples

		record = {"planes": [[0] * 90 for _ in range(15)], "pi": {"5": 2.0}, "z": 1}
		state, policy, value = records_to_samples([record], self.game)[0]
		self.assertEqual(state.shape, (15, 10, 9))
		self.assertEqual(policy.shape, (8100,))
		self.assertEqual(float(policy[5]), 1.0)
		self.assertEqual(value, 1.0)

	def test_native_generic_planes_are_preserved(self):
		from scripts.train_generic import records_to_samples

		record = {
			"planes": [[[0] * 9 for _ in range(10)] for _ in range(15)],
			"pi": {"3": 1.0},
			"z": -1,
		}
		state, policy, value = records_to_samples([record], self.game)[0]
		self.assertEqual(state.shape, (15, 10, 9))
		self.assertEqual(float(policy.sum()), 1.0)
		self.assertEqual(value, -1.0)


if __name__ == "__main__":
	unittest.main()
