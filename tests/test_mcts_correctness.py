from __future__ import annotations

import random
import unittest
from unittest.mock import patch

from alphazero.game_interface import GameInterface
from alphazero.mcts_generic import GenericMCTS, MCTSNode
from xq import constants as C
from xq.mcts import MCTS, Node
from xq.policy import legal_move_mask, move_index
from xq.state import GameState


class TinyGame(GameInterface):
	"""Root action 0 wins, action 1 draws, from the root player's POV."""

	def get_initial_state(self):
		return "root"

	def get_action_size(self):
		return 4

	def get_observation_shape(self):
		return (1,)

	def get_legal_actions(self, state):
		return {"root": [0, 1], "branch": [2, 3]}.get(state, [])

	def get_next_state(self, state, action):
		if state == "root":
			return "child_loss" if action == 0 else "child_draw"
		if state == "branch":
			return "terminal_draw"
		raise ValueError((state, action))

	def get_game_result(self, state):
		if state == "child_loss":
			return -1.0
		if state in {"child_draw", "terminal_draw"}:
			return 0.0
		return None

	def get_current_player(self, state):
		return 1 if state == "root" else -1

	def state_to_tensor(self, state):
		return state

	def get_canonical_form(self, state, player):
		return state

	def get_symmetries(self, state, pi):
		return [(state, pi)]

	def display(self, state):
		return str(state)


def uniform_policy(_state):
	return [0.25] * 4, 0.0


def immediate_capture_state() -> tuple[GameState, int]:
	board = [0] * C.NUM_SQUARES
	board[C.index_of(4, 0)] = C.make_piece(C.RED, C.PT_KING)
	board[C.index_of(4, 9)] = C.make_piece(C.BLACK, C.PT_KING)
	board[C.index_of(4, 5)] = C.make_piece(C.RED, C.PT_ROOK)
	state = GameState(board, C.RED)
	winning_action = move_index(C.index_of(4, 5), C.index_of(4, 9))
	return state, winning_action


class XiangqiMCTSTests(unittest.TestCase):
	def test_immediate_win_has_positive_q_and_dominates(self):
		state, winning_action = immediate_capture_state()

		def policy_value_fn(position):
			mask = legal_move_mask(position)
			count = sum(mask)
			policy = [value / count if count else 0.0 for value in mask]
			result = position.adjudicate_result()
			if result is None or result == "draw":
				return policy, 0.0
			winner = C.RED if result == "red_win" else C.BLACK
			value = 1.0 if position.side_to_move == winner else -1.0
			return policy, value

		random.seed(7)
		root = MCTS(dirichlet_frac=0.0).run(state, policy_value_fn, num_simulations=100)
		winning_edge = root.edges[winning_action]
		other_visits = [edge.N for action, edge in root.edges.items() if action != winning_action]
		self.assertEqual(winning_edge.Q, 1.0)
		self.assertGreater(winning_edge.N, max(other_visits))

	def test_terminal_leaf_bypasses_policy(self):
		state, winning_action = immediate_capture_state()
		winning_move = next(
			move for move in state.generate_legal_moves()
			if move_index(move.from_sq, move.to_sq) == winning_action
		)
		state.apply_move(winning_move)
		calls = 0

		def forbidden_policy(_position):
			nonlocal calls
			calls += 1
			raise AssertionError("terminal positions must not call the policy")

		value = MCTS()._expand(state, Node(None, 1.0), forbidden_policy)
		self.assertEqual(value, -1.0)
		self.assertEqual(calls, 0)

	def test_zero_temperature_is_one_hot(self):
		root = Node(None, 1.0)
		root.edges = {
			1: type("Stats", (), {"N": 2})(),
			2: type("Stats", (), {"N": 7})(),
		}
		self.assertEqual(MCTS().action_probs(root, tau=0.0), {2: 1.0})


class GenericMCTSTests(unittest.TestCase):
	def test_immediate_win_is_preferred(self):
		search = GenericMCTS(TinyGame(), dirichlet_frac=0.0)
		policy = search.search("root", uniform_policy, num_simulations=40, add_root_noise=False)
		self.assertGreater(policy[0], policy[1])

	def test_child_q_is_read_from_parent_perspective(self):
		child = MCTSNode(prior=0.0)
		child.visit_count = 1
		child.value_sum = 1.0
		self.assertEqual(child.uct_score(parent_visit=1, cpuct=0.0), -1.0)

	def test_noise_sampler_is_called_only_for_root(self):
		game = TinyGame()
		search = GenericMCTS(game)
		root = MCTSNode(1.0)
		branch = MCTSNode(1.0)
		with patch("alphazero.mcts_generic._sample_dirichlet", return_value=[0.5, 0.5]) as sampler:
			search._expand("root", root, uniform_policy, add_noise=True)
			search._expand("branch", branch, uniform_policy, add_noise=False)
		self.assertEqual(sampler.call_count, 1)

	def test_terminal_leaf_bypasses_policy(self):
		calls = 0

		def forbidden_policy(_state):
			nonlocal calls
			calls += 1
			raise AssertionError("terminal positions must not call the policy")

		node = MCTSNode(1.0)
		value = GenericMCTS(TinyGame())._simulate("child_loss", node, forbidden_policy)
		self.assertEqual(value, -1.0)
		self.assertEqual(node.value(), -1.0)
		self.assertEqual(calls, 0)

	def test_zero_temperature_is_one_hot(self):
		policy = GenericMCTS(TinyGame(), dirichlet_frac=0.0).search(
			"root", uniform_policy, num_simulations=10, temperature=0.0, add_root_noise=False
		)
		self.assertEqual(sum(policy.values()), 1.0)
		self.assertEqual(sum(1 for value in policy.values() if value == 1.0), 1)


if __name__ == "__main__":
	unittest.main()
