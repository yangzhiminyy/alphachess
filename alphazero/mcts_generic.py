from __future__ import annotations

import math
import random
from typing import Callable, Dict, Optional, Tuple, List, Any

from .game_interface import GameInterface


PolicyValueFn = Callable[[Any], Tuple[List[float], float]]


class MCTSNode:
	def __init__(self, prior: float) -> None:
		self.prior = prior
		self.visit_count = 0
		self.value_sum = 0.0
		self.children: Dict[int, MCTSNode] = {}
		self.is_expanded = False
	
	def value(self) -> float:
		return self.value_sum / max(1, self.visit_count)
	
	def uct_score(self, parent_visit: int, cpuct: float) -> float:
		u = cpuct * self.prior * math.sqrt(max(1, parent_visit)) / (1 + self.visit_count)
		# The child stores values from the child state's current-player POV.
		# Its parent is the opposing player, so exploitation uses -Q(child).
		return -self.value() + u


class GenericMCTS:
	"""Generic MCTS for any game implementing GameInterface."""
	
	def __init__(self, game: GameInterface, cpuct: float = 1.5, dirichlet_alpha: float = 0.3, dirichlet_frac: float = 0.25):
		self.game = game
		self.cpuct = cpuct
		self.dirichlet_alpha = dirichlet_alpha
		self.dirichlet_frac = dirichlet_frac
	
	def search(
		self,
		state: Any,
		policy_value_fn: PolicyValueFn,
		num_simulations: int = 200,
		temperature: float = 1.0,
		add_root_noise: bool = True,
	) -> Dict[int, float]:
		"""Run MCTS and return a temperature-adjusted visit policy."""
		root = MCTSNode(prior=1.0)

		result = self.game.get_game_result(state)
		if result is not None:
			return {}
		self._expand(state, root, policy_value_fn, add_noise=add_root_noise)

		for _ in range(num_simulations):
			self._simulate(state, root, policy_value_fn)

		counts = {action: child.visit_count for action, child in root.children.items()}
		if not counts or sum(counts.values()) == 0:
			return {}
		if temperature <= 1e-6:
			best = max(counts.items(), key=lambda item: item[1])[0]
			return {action: 1.0 if action == best else 0.0 for action in counts}
		weights = {action: count ** (1.0 / temperature) for action, count in counts.items()}
		total = sum(weights.values())
		if total <= 0:
			uniform = 1.0 / len(weights)
			return {action: uniform for action in weights}
		return {action: weight / total for action, weight in weights.items()}
	
	def _simulate(self, state: Any, node: MCTSNode, policy_value_fn: PolicyValueFn) -> float:
		# Check terminal
		result = self.game.get_game_result(state)
		if result is not None:
			node.visit_count += 1
			node.value_sum += result
			return result

		if not node.is_expanded:
			value = self._expand(state, node, policy_value_fn, add_noise=False)
			node.visit_count += 1
			node.value_sum += value
			return value

		if not node.children:
			node.visit_count += 1
			return 0.0

		# Select best child
		best_action = max(node.children.items(), key=lambda kv: kv[1].uct_score(node.visit_count, self.cpuct))[0]
		child = node.children[best_action]

		# Recurse
		next_state = self.game.get_next_state(state, best_action)
		value = -self._simulate(next_state, child, policy_value_fn)

		# Backup
		node.visit_count += 1
		node.value_sum += value

		return value

	def _expand(
		self,
		state: Any,
		node: MCTSNode,
		policy_value_fn: PolicyValueFn,
		add_noise: bool,
	) -> float:
		"""Expand one non-terminal state and return its current-player value."""
		legal = self.game.get_legal_actions(state)
		node.is_expanded = True
		if not legal:
			return 0.0

		policy, value = policy_value_fn(state)
		legal_probs = {action: max(0.0, float(policy[action])) for action in legal}
		total = sum(legal_probs.values())
		if total > 0:
			legal_probs = {action: prob / total for action, prob in legal_probs.items()}
		else:
			uniform = 1.0 / len(legal)
			legal_probs = {action: uniform for action in legal}

		if add_noise and legal_probs:
			noise = _sample_dirichlet(len(legal_probs), self.dirichlet_alpha)
			for index, action in enumerate(legal_probs):
				legal_probs[action] = (
					(1 - self.dirichlet_frac) * legal_probs[action]
					+ self.dirichlet_frac * noise[index]
				)

		for action, prob in legal_probs.items():
			node.children[action] = MCTSNode(prior=prob)
		return float(value)


def _sample_dirichlet(k: int, alpha: float) -> List[float]:
	if k <= 0:
		return []
	vals = [random.gammavariate(alpha, 1.0) for _ in range(k)]
	s = sum(vals)
	if s <= 0:
		return [1.0 / k] * k
	return [v / s for v in vals]

