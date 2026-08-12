import multiprocessing as mp
import os
import tempfile
import threading
import time
import unittest

import torch

from xq.evaluator import EvaluatorMetrics, NeuralEvaluator
from xq.model_io import LoadedCheckpoint, save_checkpoint
from xq.nn import XQNetV4
from xq.process_selfplay import (
	ProcessSelfPlayError,
	ProcessSelfPlayOptions,
	ProcessSelfPlayUnavailable,
	iter_process_self_play_games,
)
from xq.selfplay import SelfPlayConfig, default_policy_fn, iter_self_play_games


class _FixedModel(torch.nn.Module):
	def forward(self, inputs):
		batch_size = inputs.shape[0]
		base = torch.arange(8100, dtype=torch.float32, device=inputs.device) / 1000.0
		logits = base.unsqueeze(0).expand(batch_size, -1)
		values = torch.linspace(-0.25, 0.25, batch_size, device=inputs.device)
		return logits, values


class _UniformParentEvaluator:
	network_version = "v4"
	generation = 1

	def __init__(self):
		self.metrics = EvaluatorMetrics()

	def evaluate_tensors(self, tensors, legal_actions, queue_waits=None):
		started = time.perf_counter()
		results = []
		for actions in legal_actions:
			weight = 1.0 / max(1, len(actions))
			results.append(({int(action): weight for action in actions}, 0.0))
		elapsed = time.perf_counter() - started
		self.metrics.record_batch(
			len(tensors), elapsed, elapsed, 0.0, queue_waits or ()
		)
		return results


class _InvalidVersionEvaluator(_UniformParentEvaluator):
	network_version = "not-a-network-version"


def _neural_config(**overrides):
	values = {
		"engine": "mcts_nn",
		"sims": 0,
		"max_moves": 1,
		"tau_moves": 1,
		"tau_start": 1.0,
		"tau_final": 1.0,
		"network_version": "v4",
		"store_planes": False,
		"store_pi": False,
	}
	values.update(overrides)
	return SelfPlayConfig(**values)


def _process_options(**overrides):
	values = {
		"max_batch_size": 4,
		"max_wait_ms": 250.0,
		"request_timeout_s": 10.0,
		"startup_timeout_s": 20.0,
		"shutdown_timeout_s": 5.0,
		"base_seed": 700,
	}
	values.update(overrides)
	return ProcessSelfPlayOptions(**values)


class VectorizedEvaluatorTests(unittest.TestCase):
	def test_variable_legal_support_matches_individual_softmax(self):
		checkpoint = LoadedCheckpoint(
			model=_FixedModel(),
			network_version="v4",
			generation=1,
			model_config={},
			training_metadata={},
			format_version=4,
		)
		evaluator = NeuralEvaluator(checkpoint, torch.device("cpu"))
		tensors = [torch.zeros((20, 10, 9)) for _ in range(3)]
		actions = [(0, 2, 4), (9,), ()]
		results = evaluator.evaluate_tensors(tensors, actions, queue_waits=(0.001, 0.002, 0.003))

		expected = torch.softmax(torch.tensor([0.0, 0.002, 0.004]), dim=0).tolist()
		self.assertEqual(set(results[0][0]), set(actions[0]))
		for action, probability in zip(actions[0], expected):
			self.assertAlmostEqual(results[0][0][action], probability, places=6)
		self.assertEqual(results[1][0], {9: 1.0})
		self.assertEqual(results[2][0], {})
		self.assertAlmostEqual(results[0][1], -0.25, places=6)
		self.assertAlmostEqual(results[2][1], 0.25, places=6)

		metrics = evaluator.snapshot_metrics()
		self.assertEqual(metrics["requests"], 3)
		self.assertEqual(metrics["forward_calls"], 1)
		self.assertEqual(metrics["batch_size_histogram"], {3: 1})
		self.assertAlmostEqual(metrics["average_queue_wait_ms"], 2.0, places=4)
		self.assertTrue(metrics["live"])
		evaluator.close()
		self.assertFalse(evaluator.snapshot_metrics()["live"])

	def test_mismatched_batch_metadata_is_rejected(self):
		checkpoint = LoadedCheckpoint(
			model=_FixedModel(),
			network_version="v4",
			generation=1,
			model_config={},
			training_metadata={},
			format_version=4,
		)
		evaluator = NeuralEvaluator(checkpoint, torch.device("cpu"))
		with self.assertRaisesRegex(ValueError, "same length"):
			evaluator.evaluate_tensors([torch.zeros((20, 10, 9))], [])


class SpawnedSelfPlayTests(unittest.TestCase):
	def tearDown(self):
		# Coordinators own and close only their exact children; this assertion
		# catches leaked actor processes without touching unrelated children.
		leaked = [
			process
			for process in mp.active_children()
			if process.name.startswith("alphachess-selfplay-")
		]
		self.assertEqual(leaked, [])

	def test_spawned_actors_batch_parent_inference_and_preserve_order(self):
		evaluator = _UniformParentEvaluator()
		games = list(
			iter_process_self_play_games(
				_neural_config(),
				4,
				policy_fn=evaluator,
				workers=2,
				options=_process_options(),
			)
		)

		self.assertEqual([game["game_id"] for game in games], [0, 1, 2, 3])
		self.assertEqual([game["seed"] for game in games], [700, 701, 702, 703])
		self.assertTrue(all(game["result_cause"] == "move_limit" for game in games))
		metrics = evaluator.metrics.to_dict()
		self.assertEqual(metrics["requests"], 4)
		self.assertLess(metrics["forward_calls"], metrics["requests"])
		self.assertGreaterEqual(metrics["max_batch_size"], 2)

	def test_stop_during_remote_search_is_bounded_and_yields_no_partial_game(self):
		stop = threading.Event()
		timer = threading.Timer(0.25, stop.set)
		timer.start()
		started = time.perf_counter()
		try:
			games = list(
				iter_process_self_play_games(
					_neural_config(sims=10_000, max_moves=20, should_stop=stop.is_set),
					2,
					policy_fn=_UniformParentEvaluator(),
					workers=2,
					options=_process_options(max_wait_ms=1.0),
				)
			)
		finally:
			timer.cancel()
		self.assertEqual(games, [])
		self.assertLess(time.perf_counter() - started, 10.0)

	def test_actor_failure_propagates_without_completed_game(self):
		with self.assertRaisesRegex(ProcessSelfPlayError, "actor"):
			list(
				iter_process_self_play_games(
					_neural_config(),
					2,
					policy_fn=_InvalidVersionEvaluator(),
					workers=2,
					options=_process_options(),
				)
			)

	def test_explicit_process_rejects_unpickleable_custom_policy(self):
		config = SelfPlayConfig(engine="mcts", sims=0, max_moves=1)
		with self.assertRaises(ProcessSelfPlayUnavailable):
			list(
				iter_self_play_games(
					config,
					1,
					policy_fn=default_policy_fn(),
					workers=1,
					backend="process",
				)
			)

	def test_auto_uses_thread_for_single_worker(self):
		backends = []
		games = list(
			iter_self_play_games(
				SelfPlayConfig(engine="mcts", sims=0, max_moves=1),
				1,
				workers=1,
				backend="auto",
				on_backend=backends.append,
			)
		)
		self.assertEqual(backends, ["thread"])
		self.assertEqual(len(games), 1)

	@unittest.skipUnless(
		os.environ.get("ALPHACHESS_RUN_CUDA_BENCHMARK") == "1" and torch.cuda.is_available(),
		"set ALPHACHESS_RUN_CUDA_BENCHMARK=1 to run the CUDA spawn benchmark",
	)
	def test_opt_in_cuda_parent_only_benchmark(self):
		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "tiny-v4.pt")
			save_checkpoint(
				path,
				XQNetV4(channels=8, num_blocks=0, policy_channels=2, policy_hidden=8),
				"v4",
				generation=0,
			)
			evaluator = NeuralEvaluator.from_path(path, torch.device("cuda"), "v4")
			started = time.perf_counter()
			try:
				games = list(iter_process_self_play_games(
					_neural_config(max_moves=2),
					4,
					policy_fn=evaluator,
					workers=2,
					options=_process_options(max_wait_ms=2.0),
				))
				metrics = evaluator.snapshot_metrics()
			finally:
				evaluator.close()
			self.assertEqual(len(games), 4)
			self.assertGreaterEqual(metrics["max_batch_size"], 2)
			self.assertGreater(metrics["positions_per_second"], 0.0)
			self.assertLess(time.perf_counter() - started, 60.0)


if __name__ == "__main__":
	unittest.main()
