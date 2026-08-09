import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor

import torch

from xq.device import resolve_torch_device
from xq.evaluator import BatchedNeuralEvaluator, NeuralEvaluator
from xq.model_io import create_model, load_checkpoint, save_checkpoint
from xq.nn import XQNet, XQNetV3
from xq.policy import move_index
from xq.state import GameState


class V3CheckpointTests(unittest.TestCase):
	def test_compact_model_is_smaller_and_has_expected_shapes(self):
		legacy = XQNet()
		v3 = XQNetV3()
		self.assertLess(sum(p.numel() for p in v3.parameters()), sum(p.numel() for p in legacy.parameters()) // 4)
		policy, value = v3(torch.zeros((2, 18, 10, 9)))
		self.assertEqual(tuple(policy.shape), (2, 8100))
		self.assertEqual(tuple(value.shape), (2,))

	def test_v3_checkpoint_round_trip_preserves_generation(self):
		with tempfile.TemporaryDirectory() as tmp:
			path = os.path.join(tmp, "v3.pt")
			model = create_model("v3")
			save_checkpoint(path, model, "v3", generation=4, training_metadata={"loss": 1.25})
			loaded = load_checkpoint(path)
			self.assertEqual(loaded.network_version, "v3")
			self.assertEqual(loaded.generation, 4)
			self.assertEqual(loaded.training_metadata["loss"], 1.25)

	def test_raw_legacy_checkpoint_remains_loadable(self):
		with tempfile.TemporaryDirectory() as tmp:
			path = os.path.join(tmp, "legacy.pt")
			save_checkpoint(path, XQNet(), "legacy", generation=0)
			loaded = load_checkpoint(path)
			self.assertEqual(loaded.network_version, "legacy")
			self.assertIsInstance(loaded.model, XQNet)


class EvaluatorTests(unittest.TestCase):
	def _checkpoint(self, directory):
		path = os.path.join(directory, "v3.pt")
		save_checkpoint(path, XQNetV3(), "v3", generation=1)
		return path

	def test_evaluator_returns_only_normalized_legal_priors(self):
		with tempfile.TemporaryDirectory() as tmp:
			evaluator = NeuralEvaluator.from_path(self._checkpoint(tmp), resolve_torch_device("cpu"), "v3")
			state = GameState()
			state.setup_starting_position()
			actions = [move_index(move.from_sq, move.to_sq) for move in state.generate_legal_moves()]
			priors, _value = evaluator(state, actions)
			self.assertEqual(set(priors), set(actions))
			self.assertAlmostEqual(sum(priors.values()), 1.0, places=5)

	def test_concurrent_requests_are_combined(self):
		with tempfile.TemporaryDirectory() as tmp:
			evaluator = BatchedNeuralEvaluator.from_path(
				self._checkpoint(tmp), resolve_torch_device("cpu"), "v3", max_batch_size=4, max_wait_ms=20
			)
			state = GameState()
			state.setup_starting_position()
			actions = [move_index(move.from_sq, move.to_sq) for move in state.generate_legal_moves()]
			try:
				with ThreadPoolExecutor(max_workers=4) as pool:
					results = list(pool.map(lambda _index: evaluator(state.clone(), actions), range(4)))
			finally:
				evaluator.close()
			self.assertEqual(len(results), 4)
			metrics = evaluator.snapshot_metrics()
			self.assertEqual(metrics["requests"], 4)
			self.assertGreaterEqual(metrics["max_batch_size"], 2)
			self.assertLess(metrics["forward_calls"], metrics["requests"])


class LoaderIntegrationTests(unittest.TestCase):
	def test_api_and_arena_load_wrapped_v3_checkpoint(self):
		from api.server import _load_model
		from scripts.arena import create_policy_func

		with tempfile.TemporaryDirectory() as tmp:
			path = os.path.join(tmp, "v3.pt")
			save_checkpoint(path, XQNetV3(), "v3", generation=2)
			model, version = _load_model(path)
			self.assertIsNotNone(model)
			self.assertEqual(version, "v3")
			state = GameState()
			state.setup_starting_position()
			policy = create_policy_func(
				"mcts_nn", path, {"sims": 1, "strict_model": True, "device": "cpu"}
			)
			move = policy(state)
			self.assertIn(move, state.generate_legal_moves())


if __name__ == "__main__":
	unittest.main()
