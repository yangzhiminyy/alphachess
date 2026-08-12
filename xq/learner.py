from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import Dataset

from .replay import PreparedReplaySample


@dataclass(frozen=True)
class LearnerConfig:
	learning_rate: float = 3e-4
	weight_decay: float = 1e-4
	warmup_steps: int = 500
	cosine_decay_steps: int = 20_000
	minimum_learning_rate: float = 3e-5
	gradient_clip_norm: float = 1.0

	def validate(self) -> None:
		if self.learning_rate <= 0:
			raise ValueError("learning_rate must be positive")
		if self.weight_decay < 0:
			raise ValueError("weight_decay must be non-negative")
		if self.warmup_steps < 0:
			raise ValueError("warmup_steps must be non-negative")
		if self.cosine_decay_steps <= 0:
			raise ValueError("cosine_decay_steps must be positive")
		if not 0 <= self.minimum_learning_rate <= self.learning_rate:
			raise ValueError("minimum_learning_rate must be between zero and learning_rate")
		if self.gradient_clip_norm <= 0:
			raise ValueError("gradient_clip_norm must be positive")


@dataclass(frozen=True)
class SparsePolicyBatch:
	planes: torch.Tensor
	action_indices: torch.Tensor
	policy_targets: torch.Tensor
	action_mask: torch.Tensor
	value_targets: torch.Tensor
	value_weights: torch.Tensor

	@property
	def size(self) -> int:
		return int(self.planes.shape[0])

	def to(self, device: Any, non_blocking: bool = False) -> "SparsePolicyBatch":
		return SparsePolicyBatch(
			planes=self.planes.to(device, non_blocking=non_blocking),
			action_indices=self.action_indices.to(device, non_blocking=non_blocking),
			policy_targets=self.policy_targets.to(device, non_blocking=non_blocking),
			action_mask=self.action_mask.to(device, non_blocking=non_blocking),
			value_targets=self.value_targets.to(device, non_blocking=non_blocking),
			value_weights=self.value_weights.to(device, non_blocking=non_blocking),
		)

	def pin_memory(self) -> "SparsePolicyBatch":
		"""Let DataLoader pin every tensor in this custom sparse batch."""
		return SparsePolicyBatch(
			planes=self.planes.pin_memory(),
			action_indices=self.action_indices.pin_memory(),
			policy_targets=self.policy_targets.pin_memory(),
			action_mask=self.action_mask.pin_memory(),
			value_targets=self.value_targets.pin_memory(),
			value_weights=self.value_weights.pin_memory(),
		)


class PreparedReplayDataset(Dataset):
	"""Dataset over tensors prepared once by ``prepare_replay_samples``."""

	def __init__(self, samples: Sequence[PreparedReplaySample]) -> None:
		self.samples = tuple(samples)

	def __len__(self) -> int:
		return len(self.samples)

	def __getitem__(self, index: int) -> PreparedReplaySample:
		return self.samples[index]


def collate_sparse_samples(samples: Sequence[PreparedReplaySample]) -> SparsePolicyBatch:
	if not samples:
		raise ValueError("cannot collate an empty replay batch")
	max_actions = max(int(sample.actions.numel()) for sample in samples)
	if max_actions <= 0:
		raise ValueError("every replay sample must contain legal actions")
	batch_size = len(samples)
	action_indices = torch.zeros((batch_size, max_actions), dtype=torch.long)
	policy_targets = torch.zeros((batch_size, max_actions), dtype=torch.float32)
	action_mask = torch.zeros((batch_size, max_actions), dtype=torch.bool)
	for row, sample in enumerate(samples):
		count = int(sample.actions.numel())
		if sample.actions.ndim != 1 or sample.probabilities.ndim != 1 or count != sample.probabilities.numel():
			raise ValueError("sparse policy actions and probabilities must be equal-length vectors")
		if count <= 0:
			raise ValueError("every replay sample must contain legal actions")
		action_indices[row, :count] = sample.actions
		policy_targets[row, :count] = sample.probabilities
		action_mask[row, :count] = True
	return SparsePolicyBatch(
		planes=torch.stack([sample.planes for sample in samples]).contiguous(),
		action_indices=action_indices,
		policy_targets=policy_targets,
		action_mask=action_mask,
		value_targets=torch.stack([sample.value for sample in samples]).reshape(batch_size),
		value_weights=torch.stack([sample.value_weight for sample in samples]).reshape(batch_size),
	)


def compute_masked_losses(
	logits: torch.Tensor,
	values: torch.Tensor,
	batch: SparsePolicyBatch,
) -> Dict[str, torch.Tensor]:
	"""Compute legal-support policy loss and terminal-cause-weighted value loss."""
	if logits.ndim != 2 or logits.shape[0] != batch.size:
		raise ValueError("logits must have shape [batch, action_size]")
	if batch.action_indices.ndim != 2 or batch.action_indices.shape != batch.action_mask.shape:
		raise ValueError("action indices and mask must have equal [batch, legal] shapes")
	if batch.policy_targets.shape != batch.action_indices.shape:
		raise ValueError("policy targets must match action indices")
	if not torch.all(batch.action_mask.any(dim=1)):
		raise ValueError("every sample must contain at least one legal action")
	valid_actions = batch.action_indices[batch.action_mask]
	if torch.any(valid_actions < 0) or torch.any(valid_actions >= logits.shape[1]):
		raise ValueError("sparse action index is outside model action space")

	legal_logits = logits.gather(1, batch.action_indices)
	legal_logits = legal_logits.masked_fill(~batch.action_mask, torch.finfo(logits.dtype).min)
	targets = batch.policy_targets.masked_fill(~batch.action_mask, 0.0)
	if torch.any(targets < 0) or not torch.all(torch.isfinite(targets)):
		raise ValueError("policy targets must be finite and non-negative")
	target_sums = targets.sum(dim=1, keepdim=True)
	if torch.any(target_sums <= 0):
		raise ValueError("every policy target must have positive probability mass")
	targets = targets / target_sums
	log_probabilities = F.log_softmax(legal_logits, dim=1)
	policy_per_sample = -(targets * log_probabilities).sum(dim=1)
	positive_targets = targets > 0
	log_targets = torch.zeros_like(targets)
	log_targets[positive_targets] = torch.log(targets[positive_targets])
	kl_per_sample = torch.where(
		positive_targets,
		targets * (log_targets - log_probabilities),
		torch.zeros_like(targets),
	).sum(dim=1)

	values = values.reshape(-1)
	if values.shape != batch.value_targets.shape:
		raise ValueError("values and value targets must have shape [batch]")
	if torch.any(batch.value_weights < 0) or not torch.all(torch.isfinite(batch.value_weights)):
		raise ValueError("value weights must be finite and non-negative")
	value_squared_error = (values - batch.value_targets).square()
	value_weight_sum = batch.value_weights.sum()
	weighted_value_error_sum = (value_squared_error * batch.value_weights).sum()
	# Average over all samples so a 0.05 truncation weight remains 5% of a
	# confirmed terminal target even in an all-truncation batch.
	value_loss = weighted_value_error_sum / max(batch.size, 1)
	policy_loss = policy_per_sample.mean()
	policy_kl = kl_per_sample.mean()

	decisive = (batch.value_targets != 0) & (batch.value_weights > 0)
	value_sign_correct = (
		(torch.sign(values[decisive]) == torch.sign(batch.value_targets[decisive])).float().sum()
		if torch.any(decisive)
		else values.new_zeros(())
	)
	value_sign_count = decisive.sum()
	value_sign_accuracy = value_sign_correct / value_sign_count.clamp_min(1)
	return {
		"loss": policy_loss + value_loss,
		"total_loss": policy_loss + value_loss,
		"policy_loss": policy_loss,
		"value_loss": value_loss,
		"policy_kl": policy_kl,
		"value_sign_accuracy": value_sign_accuracy,
		"policy_loss_sum": policy_per_sample.sum(),
		"policy_kl_sum": kl_per_sample.sum(),
		"weighted_value_error_sum": weighted_value_error_sum,
		"value_weight_sum": value_weight_sum,
		"value_sign_correct": value_sign_correct,
		"value_sign_count": value_sign_count,
	}


# Short compatibility name for callers that treat policy and value as one objective.
compute_losses = compute_masked_losses


def _empty_metrics() -> Dict[str, float]:
	return {
		"total_loss": 0.0,
		"policy_loss": 0.0,
		"value_loss": 0.0,
		"policy_kl": 0.0,
		"value_sign_accuracy": 0.0,
		"samples": 0,
		"value_accuracy_samples": 0,
	}


def _finalize_metrics(accumulator: Mapping[str, float]) -> Dict[str, float]:
	samples = int(accumulator["samples"])
	if samples <= 0:
		return _empty_metrics()
	policy_loss = accumulator["policy_loss_sum"] / samples
	policy_kl = accumulator["policy_kl_sum"] / samples
	value_loss = accumulator["value_error_sum"] / samples
	accuracy_samples = int(accumulator["value_sign_count"])
	return {
		"total_loss": policy_loss + value_loss,
		"policy_loss": policy_loss,
		"value_loss": value_loss,
		"policy_kl": policy_kl,
		"value_sign_accuracy": accumulator["value_sign_correct"] / max(1, accuracy_samples),
		"samples": samples,
		"value_accuracy_samples": accuracy_samples,
	}


def _accumulate_metrics(accumulator: Dict[str, float], losses: Mapping[str, torch.Tensor], size: int) -> None:
	accumulator["samples"] += size
	accumulator["policy_loss_sum"] += float(losses["policy_loss_sum"].detach())
	accumulator["policy_kl_sum"] += float(losses["policy_kl_sum"].detach())
	accumulator["value_error_sum"] += float(losses["weighted_value_error_sum"].detach())
	accumulator["value_weight_sum"] += float(losses["value_weight_sum"].detach())
	accumulator["value_sign_correct"] += float(losses["value_sign_correct"].detach())
	accumulator["value_sign_count"] += int(losses["value_sign_count"].detach())


def _metric_accumulator() -> Dict[str, float]:
	return {
		"samples": 0,
		"policy_loss_sum": 0.0,
		"policy_kl_sum": 0.0,
		"value_error_sum": 0.0,
		"value_weight_sum": 0.0,
		"value_sign_correct": 0.0,
		"value_sign_count": 0,
	}


def evaluate_model(model: nn.Module, loader, device: Any) -> Dict[str, float]:
	"""Evaluate without updating parameters and restore the caller's train/eval mode."""
	was_training = model.training
	model.eval()
	accumulator = _metric_accumulator()
	try:
		with torch.inference_mode():
			for batch in loader:
				batch = batch.to(device, non_blocking=(torch.device(device).type == "cuda"))
				logits, values = model(batch.planes)
				losses = compute_masked_losses(logits, values, batch)
				_accumulate_metrics(accumulator, losses, batch.size)
	finally:
		model.train(was_training)
	return _finalize_metrics(accumulator)


def _learning_rate_multiplier(step: int, config: LearnerConfig) -> float:
	if config.warmup_steps > 0 and step < config.warmup_steps:
		return (step + 1) / config.warmup_steps
	progress = min(
		max(step - config.warmup_steps, 0) / max(config.cosine_decay_steps, 1),
		1.0,
	)
	minimum_ratio = config.minimum_learning_rate / config.learning_rate
	cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
	return minimum_ratio + (1.0 - minimum_ratio) * cosine


def build_optimizer_and_scheduler(
	model: nn.Module,
	config: LearnerConfig,
) -> Tuple[AdamW, LambdaLR]:
	config.validate()
	optimizer = AdamW(
		model.parameters(),
		lr=config.learning_rate,
		weight_decay=config.weight_decay,
	)
	scheduler = LambdaLR(optimizer, lr_lambda=lambda step: _learning_rate_multiplier(step, config))
	return optimizer, scheduler


def learner_config_fingerprint(config: LearnerConfig) -> str:
	config.validate()
	payload = json.dumps(asdict(config), sort_keys=True, separators=(",", ":"))
	return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LearnerResumeState:
	restored: bool
	global_step: int
	reason: str
	source_champion_identity: Optional[str]


def snapshot_learner_state(
	optimizer: Optimizer,
	scheduler: LambdaLR,
	global_step: int,
	config: LearnerConfig,
	source_champion_identity: str,
) -> Dict[str, Any]:
	if global_step < 0:
		raise ValueError("global_step must be non-negative")
	return {
		"optimizer_state_dict": optimizer.state_dict(),
		"scheduler_state_dict": scheduler.state_dict(),
		"trainer_state": {
			"optimizer_type": "AdamW",
			"scheduler_type": "warmup_cosine",
			"global_step": int(global_step),
			"source_champion_identity": str(source_champion_identity),
			"learner_config": asdict(config),
			"learner_config_fingerprint": learner_config_fingerprint(config),
		},
	}


def _optimizer_state_to_parameter_devices(optimizer: Optimizer) -> None:
	for parameter, state in optimizer.state.items():
		if not isinstance(parameter, torch.Tensor):
			continue
		for key, value in tuple(state.items()):
			if isinstance(value, torch.Tensor):
				state[key] = value.to(parameter.device)


def restore_learner_state(
	optimizer: Optimizer,
	scheduler: LambdaLR,
	config: LearnerConfig,
	optimizer_state_dict: Optional[Mapping[str, Any]],
	scheduler_state_dict: Optional[Mapping[str, Any]],
	trainer_state: Optional[Mapping[str, Any]],
	expected_source_champion_identity: Optional[str] = None,
) -> LearnerResumeState:
	"""Restore a matching learner state; missing legacy state starts cleanly."""
	if optimizer_state_dict is None and scheduler_state_dict is None:
		return LearnerResumeState(False, 0, "legacy_checkpoint_without_learner_state", None)
	if optimizer_state_dict is None or scheduler_state_dict is None or trainer_state is None:
		raise ValueError("learner checkpoint has incomplete optimizer/scheduler state")
	if trainer_state.get("optimizer_type") != "AdamW":
		raise ValueError("learner checkpoint optimizer type is incompatible")
	if trainer_state.get("scheduler_type") != "warmup_cosine":
		raise ValueError("learner checkpoint scheduler type is incompatible")
	expected_fingerprint = learner_config_fingerprint(config)
	if trainer_state.get("learner_config_fingerprint") != expected_fingerprint:
		raise ValueError("learner checkpoint configuration is incompatible")
	source_identity = str(trainer_state.get("source_champion_identity") or "")
	if expected_source_champion_identity is not None and source_identity != str(expected_source_champion_identity):
		raise ValueError("learner checkpoint source champion is incompatible")
	global_step = int(trainer_state.get("global_step", 0))
	if global_step < 0:
		raise ValueError("learner checkpoint global_step must be non-negative")
	optimizer.load_state_dict(dict(optimizer_state_dict))
	_optimizer_state_to_parameter_devices(optimizer)
	scheduler.load_state_dict(dict(scheduler_state_dict))
	return LearnerResumeState(True, global_step, "restored", source_identity)


def train_epoch(
	model: nn.Module,
	loader,
	device: Any,
	optimizer: Optimizer,
	scheduler: LambdaLR,
	global_step: int,
	gradient_clip_norm: float = 1.0,
) -> Dict[str, float]:
	if gradient_clip_norm <= 0:
		raise ValueError("gradient_clip_norm must be positive")
	model.train()
	accumulator = _metric_accumulator()
	gradient_norm_sum = 0.0
	gradient_norm_max = 0.0
	clipped_steps = 0
	steps = 0
	for batch in loader:
		batch = batch.to(device, non_blocking=(torch.device(device).type == "cuda"))
		optimizer.zero_grad(set_to_none=True)
		logits, values = model(batch.planes)
		losses = compute_masked_losses(logits, values, batch)
		losses["loss"].backward()
		gradient_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clip_norm))
		if not math.isfinite(gradient_norm):
			raise FloatingPointError("non-finite gradient norm")
		optimizer.step()
		scheduler.step()
		global_step += 1
		steps += 1
		gradient_norm_sum += gradient_norm
		gradient_norm_max = max(gradient_norm_max, gradient_norm)
		clipped_steps += int(gradient_norm > gradient_clip_norm)
		_accumulate_metrics(accumulator, losses, batch.size)
	metrics = _finalize_metrics(accumulator)
	metrics.update(
		{
			"global_step": global_step,
			"optimizer_steps": steps,
			"learning_rate": float(optimizer.param_groups[0]["lr"]),
			"gradient_norm_mean": gradient_norm_sum / max(1, steps),
			"gradient_norm_max": gradient_norm_max,
			"clipped_steps": clipped_steps,
		}
	)
	return metrics


@dataclass(frozen=True)
class EarlyStoppingState:
	best_validation_loss: float = math.inf
	bad_epochs: int = 0


def update_early_stopping(
	state: EarlyStoppingState,
	validation_loss: float,
	patience: int,
	minimum_delta: float = 0.0,
) -> Tuple[EarlyStoppingState, bool]:
	if patience <= 0:
		raise ValueError("patience must be positive")
	if minimum_delta < 0:
		raise ValueError("minimum_delta must be non-negative")
	if not math.isfinite(validation_loss):
		raise ValueError("validation_loss must be finite")
	if validation_loss < state.best_validation_loss - minimum_delta:
		updated = EarlyStoppingState(validation_loss, 0)
	else:
		updated = EarlyStoppingState(state.best_validation_loss, state.bad_epochs + 1)
	return updated, updated.bad_epochs >= patience
