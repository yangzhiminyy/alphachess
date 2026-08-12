from __future__ import annotations

import os
import tempfile
import unittest

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from xq.learner import (
	EarlyStoppingState,
	LearnerConfig,
	PreparedReplayDataset,
	build_optimizer_and_scheduler,
	collate_sparse_samples,
	compute_masked_losses,
	evaluate_model,
	restore_learner_state,
	snapshot_learner_state,
	train_epoch,
	update_early_stopping,
)
from xq.model_io import checkpoint_metadata, load_checkpoint, save_checkpoint
from xq.nn import XQNetV4
from xq.replay import PreparedReplaySample


def _sample(actions, probabilities, value=1.0, value_weight=1.0, marker=0.0):
	planes = torch.zeros((1, 10, 9), dtype=torch.float32)
	planes[0, 0, 0] = marker
	return PreparedReplaySample(
		game_id=f"game-{marker}",
		ply=0,
		result_cause="checkmate",
		planes=planes,
		actions=torch.tensor(actions, dtype=torch.long),
		probabilities=torch.tensor(probabilities, dtype=torch.float32),
		value=torch.tensor(value, dtype=torch.float32),
		value_weight=torch.tensor(value_weight, dtype=torch.float32),
	)


class TinyPolicyValue(nn.Module):
	def __init__(self, action_size=6):
		super().__init__()
		self.policy = nn.Linear(90, action_size)
		self.value = nn.Linear(90, 1)

	def forward(self, planes):
		flat = planes.reshape(planes.shape[0], -1)
		return self.policy(flat), torch.tanh(self.value(flat)).squeeze(-1)


class SparsePolicyLossTests(unittest.TestCase):
	def test_illegal_high_logit_is_ignored_and_has_zero_gradient(self):
		batch = collate_sparse_samples([_sample([1, 2], [0.75, 0.25])])
		low = torch.zeros((1, 6), requires_grad=True)
		high = torch.zeros((1, 6), requires_grad=True)
		high.data[0, 5] = 1_000.0
		low_loss = compute_masked_losses(low, torch.tensor([0.0]), batch)["policy_loss"]
		high_losses = compute_masked_losses(high, torch.tensor([0.0]), batch)
		self.assertAlmostEqual(
			float(low_loss.detach()), float(high_losses["policy_loss"].detach()), places=6
		)
		high_losses["policy_loss"].backward()
		self.assertEqual(float(high.grad[0, 5]), 0.0)

	def test_zero_visit_legal_action_remains_in_normalization(self):
		batch = collate_sparse_samples([_sample([1, 2], [1.0, 0.0])])
		loss = compute_masked_losses(torch.zeros((1, 4)), torch.tensor([1.0]), batch)["policy_loss"]
		self.assertAlmostEqual(float(loss), torch.log(torch.tensor(2.0)).item(), places=6)

	def test_variable_legal_counts_pad_without_loss_or_nan(self):
		batch = collate_sparse_samples([
			_sample([0], [1.0], value=0.0, value_weight=0.0),
			_sample([1, 2, 3], [0.2, 0.3, 0.5], value=0.0, value_weight=0.0, marker=1.0),
		])
		self.assertEqual(tuple(batch.action_indices.shape), (2, 3))
		self.assertEqual(batch.action_mask.tolist(), [[True, False, False], [True, True, True]])
		losses = compute_masked_losses(torch.zeros((2, 5)), torch.zeros(2), batch)
		self.assertTrue(torch.isfinite(losses["loss"]))
		self.assertEqual(float(losses["value_loss"]), 0.0)

	def test_low_value_weight_reduces_absolute_value_loss(self):
		batch = collate_sparse_samples([_sample([0], [1.0], value=1.0, value_weight=0.05)])
		losses = compute_masked_losses(torch.zeros((1, 2)), torch.tensor([0.0]), batch)
		self.assertAlmostEqual(float(losses["value_loss"]), 0.05, places=6)


class LearnerEvaluationTests(unittest.TestCase):
	def test_evaluation_is_read_only_and_restores_training_mode(self):
		model = TinyPolicyValue()
		model.train()
		samples = [_sample([0, 1], [0.5, 0.5], marker=1.0), _sample([2], [1.0], value=-1.0, marker=2.0)]
		loader = DataLoader(PreparedReplayDataset(samples), batch_size=2, collate_fn=collate_sparse_samples)
		before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
		metrics = evaluate_model(model, loader, "cpu")
		self.assertTrue(model.training)
		self.assertEqual(metrics["samples"], 2)
		self.assertIn("policy_kl", metrics)
		self.assertEqual(before.keys(), model.state_dict().keys())
		for name, tensor in model.state_dict().items():
			self.assertTrue(torch.equal(before[name], tensor))

	def test_train_epoch_reports_clipping_and_steps_scheduler(self):
		model = TinyPolicyValue()
		config = LearnerConfig(warmup_steps=2, cosine_decay_steps=4)
		optimizer, scheduler = build_optimizer_and_scheduler(model, config)
		loader = DataLoader(
			PreparedReplayDataset([_sample([0, 1], [0.5, 0.5], marker=10.0)]),
			batch_size=1,
			collate_fn=collate_sparse_samples,
		)
		metrics = train_epoch(model, loader, "cpu", optimizer, scheduler, global_step=4, gradient_clip_norm=0.01)
		self.assertEqual(metrics["global_step"], 5)
		self.assertEqual(metrics["optimizer_steps"], 1)
		self.assertGreaterEqual(metrics["clipped_steps"], 0)
		self.assertTrue(0 < metrics["learning_rate"] <= config.learning_rate)

	def test_early_stopping_signal_tracks_patience(self):
		state, stop = update_early_stopping(EarlyStoppingState(), 2.0, patience=2)
		self.assertFalse(stop)
		state, stop = update_early_stopping(state, 2.1, patience=2)
		self.assertFalse(stop)
		state, stop = update_early_stopping(state, 2.2, patience=2)
		self.assertTrue(stop)


class LearnerCheckpointTests(unittest.TestCase):
	@staticmethod
	def _small_model():
		return XQNetV4(channels=4, num_blocks=0, policy_channels=2, policy_hidden=4)

	@staticmethod
	def _step(model, optimizer, scheduler, inputs):
		optimizer.zero_grad(set_to_none=True)
		policy, value = model(inputs)
		loss = policy[:, :3].square().mean() + value.square().mean()
		loss.backward()
		optimizer.step()
		scheduler.step()

	def test_format_five_state_round_trip_and_resume_equivalence(self):
		torch.manual_seed(7)
		model_a = self._small_model()
		config = LearnerConfig(warmup_steps=2, cosine_decay_steps=8)
		optimizer_a, scheduler_a = build_optimizer_and_scheduler(model_a, config)
		inputs = torch.randn((2, 20, 10, 9))
		self._step(model_a, optimizer_a, scheduler_a, inputs)
		snapshot = snapshot_learner_state(optimizer_a, scheduler_a, 1, config, "champion-sha")

		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "candidate.pt")
			save_checkpoint(path, model_a, "v4", generation=18, **snapshot)
			loaded = load_checkpoint(path, "cpu", expected_network_version="v4")
			self.assertEqual(loaded.format_version, 5)
			self.assertIsNotNone(loaded.optimizer_state_dict)
			self.assertIsNotNone(loaded.scheduler_state_dict)
			metadata = checkpoint_metadata(path)
			self.assertTrue(metadata["has_optimizer_state"])
			self.assertEqual(metadata["trainer_state"]["global_step"], 1)

			model_b = loaded.model
			optimizer_b, scheduler_b = build_optimizer_and_scheduler(model_b, config)
			resume = restore_learner_state(
				optimizer_b,
				scheduler_b,
				config,
				loaded.optimizer_state_dict,
				loaded.scheduler_state_dict,
				loaded.trainer_state,
				expected_source_champion_identity="champion-sha",
			)
			self.assertTrue(resume.restored)
			self.assertEqual(resume.global_step, 1)
			self._step(model_a, optimizer_a, scheduler_a, inputs)
			self._step(model_b, optimizer_b, scheduler_b, inputs)
			for parameter_a, parameter_b in zip(model_a.parameters(), model_b.parameters()):
				self.assertTrue(torch.allclose(parameter_a, parameter_b, atol=1e-7, rtol=1e-6))

	def test_legacy_format_four_checkpoint_initializes_fresh_learner(self):
		model = self._small_model()
		with tempfile.TemporaryDirectory() as directory:
			path = os.path.join(directory, "legacy-v4.pt")
			torch.save({
				"format_version": 4,
				"network_version": "v4",
				"generation": 17,
				"model_config": model.model_config,
				"state_dict": model.state_dict(),
				"training_metadata": {"iteration": 34},
			}, path)
			loaded = load_checkpoint(path)
			self.assertEqual(loaded.generation, 17)
			self.assertIsNone(loaded.optimizer_state_dict)
			config = LearnerConfig()
			optimizer, scheduler = build_optimizer_and_scheduler(loaded.model, config)
			resume = restore_learner_state(
				optimizer, scheduler, config,
				loaded.optimizer_state_dict, loaded.scheduler_state_dict, loaded.trainer_state,
			)
			self.assertFalse(resume.restored)
			self.assertEqual(resume.global_step, 0)
			self.assertIn("legacy_checkpoint", resume.reason)

	def test_incompatible_learner_configuration_is_rejected(self):
		model = self._small_model()
		config = LearnerConfig(warmup_steps=2)
		optimizer, scheduler = build_optimizer_and_scheduler(model, config)
		snapshot = snapshot_learner_state(optimizer, scheduler, 0, config, "champion")
		other_optimizer, other_scheduler = build_optimizer_and_scheduler(model, LearnerConfig(warmup_steps=3))
		with self.assertRaisesRegex(ValueError, "configuration is incompatible"):
			restore_learner_state(
				other_optimizer,
				other_scheduler,
				LearnerConfig(warmup_steps=3),
				snapshot["optimizer_state_dict"],
				snapshot["scheduler_state_dict"],
				snapshot["trainer_state"],
			)


if __name__ == "__main__":
	unittest.main()
