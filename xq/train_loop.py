from __future__ import annotations

import os
import time
import json
from dataclasses import dataclass
from typing import Dict, List, Optional, Callable

from .selfplay import SelfPlayConfig, self_play_game, save_jsonl


@dataclass
class TrainLoopConfig:
	games_per_batch: int = 10
	sims_per_move: int = 100
	max_moves: int = 150
	train_epochs: int = 3
	train_batch_size: int = 32
	train_lr: float = 1e-3
	max_iterations: int = 100
	model_path: str = "models/latest.pt"
	data_dir: str = "data"
	use_nn: bool = True
	replay_window_files: int = 20
	replay_max_samples: int = 50_000
	arena_games: int = 4
	arena_sims: int = 50
	promotion_threshold: float = 0.55
	device: str = "auto"


@dataclass
class TrainLoopStatus:
	running: bool = False
	iteration: int = 0
	games_played: int = 0
	samples_collected: int = 0
	last_train_loss: float = 0.0
	current_model: str = ""
	candidate_model: str = ""
	replay_samples: int = 0
	candidate_score: Optional[float] = None
	promoted: Optional[bool] = None
	requested_device: str = "auto"
	active_device: str = ""
	device_name: str = ""
	error: str = ""
	message: str = ""
	
	def to_dict(self):
		return {
			"running": self.running,
			"iteration": self.iteration,
			"games_played": self.games_played,
			"samples_collected": self.samples_collected,
			"last_train_loss": self.last_train_loss,
			"current_model": self.current_model,
			"candidate_model": self.candidate_model,
			"replay_samples": self.replay_samples,
			"candidate_score": self.candidate_score,
			"promoted": self.promoted,
			"requested_device": self.requested_device,
			"active_device": self.active_device,
			"device_name": self.device_name,
			"error": self.error,
			"message": self.message,
		}


_global_status = TrainLoopStatus()
_stop_requested = False


def get_status() -> TrainLoopStatus:
	return _global_status


def request_stop() -> None:
	global _stop_requested
	_stop_requested = True


def _candidate_path(model_path: str) -> str:
	root, extension = os.path.splitext(model_path)
	return f"{root}.candidate{extension or '.pt'}"


def load_replay_records(data_dir: str, max_files: int, max_samples: int) -> List[Dict]:
	"""Load records from the newest replay files and keep the newest samples."""
	if max_files <= 0 or max_samples <= 0 or not os.path.isdir(data_dir):
		return []
	paths = [
		os.path.join(data_dir, name)
		for name in os.listdir(data_dir)
		if name.endswith(".jsonl") and os.path.isfile(os.path.join(data_dir, name))
	]
	paths.sort(key=lambda path: (os.path.getmtime(path), path))
	paths = paths[-max_files:]
	records: List[Dict] = []
	for path in paths:
		with open(path, "r", encoding="utf-8") as replay_file:
			for line_number, line in enumerate(replay_file, 1):
				if not line.strip():
					continue
				try:
					game = json.loads(line)
				except json.JSONDecodeError as exc:
					raise ValueError(f"invalid replay JSON in {path}:{line_number}") from exc
				records.extend(game.get("records", []))
	return records[-max_samples:]


def should_promote(candidate_score: Optional[float], threshold: float, champion_exists: bool, arena_games: int) -> bool:
	if not champion_exists or arena_games <= 0:
		return True
	return candidate_score is not None and candidate_score >= threshold


def apply_promotion_decision(candidate_path: str, champion_path: str, promote: bool) -> None:
	"""Atomically promote a candidate, or leave both checkpoints untouched."""
	if promote:
		os.replace(candidate_path, champion_path)


def _notify(message: str, status_callback: Optional[Callable[[str], None]]) -> None:
	_global_status.message = message
	if status_callback:
		status_callback(message)


def _train_loop_iteration_impl(config: TrainLoopConfig, status_callback: Optional[Callable[[str], None]]) -> bool:
	global _global_status, _stop_requested
	from .device import describe_torch_device, resolve_torch_device

	device = resolve_torch_device(config.device)
	_global_status.active_device, _global_status.device_name = describe_torch_device(device)
	if _stop_requested:
		_notify("已停止", status_callback)
		_global_status.running = False
		return False

	os.makedirs(config.data_dir, exist_ok=True)
	champion_exists = os.path.exists(config.model_path)
	timestamp = time.strftime("%Y%m%d_%H%M%S")
	jsonl_path = os.path.join(config.data_dir, f"sp_{timestamp}_{_global_status.iteration:04d}.jsonl")
	use_champion = config.use_nn and champion_exists
	engine_label = "冠军网络 + MCTS" if use_champion else "基线 MCTS（bootstrap）"
	_notify(f"自对弈中 ({config.games_per_batch} 局, {engine_label})...", status_callback)

	sp_config = SelfPlayConfig(
		engine="mcts_nn" if use_champion else "mcts",
		sims=config.sims_per_move,
		max_moves=config.max_moves,
		model_path=config.model_path if use_champion else None,
		allow_model_fallback=False,
		device=str(device),
		store_planes=True,
		store_pi=True,
	)
	games = []
	for _ in range(config.games_per_batch):
		if _stop_requested:
			_notify("已停止", status_callback)
			_global_status.running = False
			return False
		game = self_play_game(sp_config)
		games.append(game)
		_global_status.games_played += 1
		_global_status.samples_collected += len(game["records"])
	save_jsonl(jsonl_path, games)

	if _stop_requested:
		_notify("已停止", status_callback)
		_global_status.running = False
		return False

	records = load_replay_records(
		config.data_dir,
		max_files=config.replay_window_files,
		max_samples=config.replay_max_samples,
	)
	_global_status.replay_samples = len(records)
	if not records:
		raise RuntimeError("self-play completed but the replay window contains no training records")
	_notify(f"训练候选模型中 ({len(records)} samples, {config.train_epochs} epochs)...", status_callback)

	from .nn import XQNet
	import torch
	import torch.nn as nn
	import torch.nn.functional as F
	import torch.optim as optim
	from torch.utils.data import Dataset, DataLoader
	from . import constants as C

	class XQDataset(Dataset):
		def __init__(self, replay_records):
			self.records = replay_records

		def __len__(self):
			return len(self.records)

		def __getitem__(self, index):
			record = self.records[index]
			planes = record["planes"]
			if len(planes) != 15:
				raise ValueError(f"record {index} must contain 15 planes")
			if len(planes[0]) == C.RANKS and isinstance(planes[0][0], list):
				tensor_planes = torch.tensor(planes, dtype=torch.float32)
			else:
				tensor_planes = torch.zeros((15, C.RANKS, C.FILES), dtype=torch.float32)
				for channel in range(15):
					if len(planes[channel]) != C.NUM_SQUARES:
						raise ValueError(f"record {index} plane {channel} must contain 90 squares")
					for square in range(C.NUM_SQUARES):
						tensor_planes[channel, C.rank_of(square), C.file_of(square)] = float(planes[channel][square])
			policy = torch.zeros(C.NUM_SQUARES * C.NUM_SQUARES, dtype=torch.float32)
			for action, probability in record.get("pi", {}).items():
				policy[int(action)] = float(probability)
			policy_sum = policy.sum()
			if policy_sum > 0:
				policy /= policy_sum
			return tensor_planes, policy, torch.tensor(float(record["z"]), dtype=torch.float32)

	dataset = XQDataset(records)
	loader = DataLoader(dataset, batch_size=config.train_batch_size, shuffle=True)
	model = XQNet().to(device)
	if champion_exists:
		try:
			model.load_state_dict(torch.load(config.model_path, map_location=device))
		except Exception as exc:
			raise RuntimeError(f"incompatible champion checkpoint {config.model_path}: {exc}") from exc

	optimizer = optim.Adam(model.parameters(), lr=config.train_lr, weight_decay=1e-4)
	criterion_value = nn.MSELoss()
	total_loss = 0.0
	batches_trained = 0
	for _ in range(config.train_epochs):
		if _stop_requested:
			break
		model.train()
		for planes, pi_target, z_target in loader:
			planes = planes.to(device)
			pi_target = pi_target.to(device)
			z_target = z_target.to(device)
			optimizer.zero_grad()
			logits, value = model(planes)
			loss_policy = -(pi_target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
			loss_value = criterion_value(value, z_target)
			loss = loss_policy + loss_value
			loss.backward()
			optimizer.step()
			total_loss += loss.item()
			batches_trained += 1
	if _stop_requested:
		_notify("已停止", status_callback)
		_global_status.running = False
		return False

	avg_loss = total_loss / max(1, batches_trained)
	_global_status.last_train_loss = avg_loss
	os.makedirs(os.path.dirname(config.model_path) or ".", exist_ok=True)
	candidate_path = _candidate_path(config.model_path)
	torch.save(model.state_dict(), candidate_path)
	_global_status.candidate_model = candidate_path

	candidate_score: Optional[float] = None
	if champion_exists and config.arena_games > 0:
		_notify(f"候选模型竞技评估中 ({config.arena_games} games)...", status_callback)
		from scripts.arena import arena

		arena_games = config.arena_games if config.arena_games % 2 == 0 else config.arena_games + 1
		arena_result = arena(
			engine_a="mcts_nn",
			engine_b="mcts_nn",
			model_a=candidate_path,
			model_b=config.model_path,
			params_a={"sims": config.arena_sims, "strict_model": True, "device": str(device)},
			params_b={"sims": config.arena_sims, "strict_model": True, "device": str(device)},
			n_games=arena_games,
			verbose=False,
		)
		candidate_score = float(arena_result["win_rate"])
	_global_status.candidate_score = candidate_score

	promoted = should_promote(candidate_score, config.promotion_threshold, champion_exists, config.arena_games)
	_global_status.promoted = promoted
	if promoted:
		apply_promotion_decision(candidate_path, config.model_path, True)
		_notify(f"候选模型已晋级，损失: {avg_loss:.4f}, score: {candidate_score}", status_callback)
	else:
		_notify(
			f"候选模型未晋级，冠军保持不变，损失: {avg_loss:.4f}, score: {candidate_score:.3f}",
			status_callback,
		)
	_global_status.current_model = config.model_path
	_global_status.iteration += 1
	return True


def train_loop_iteration(config: TrainLoopConfig, status_callback: Optional[Callable[[str], None]] = None) -> bool:
	"""Run one guarded self-play, replay training, and promotion iteration."""
	global _global_status
	try:
		return _train_loop_iteration_impl(config, status_callback)
	except Exception as exc:
		_global_status.error = str(exc)
		_global_status.running = False
		_notify(f"训练循环错误: {exc}", status_callback)
		return False


def run_train_loop(config: TrainLoopConfig, status_callback: Optional[Callable[[str], None]] = None) -> None:
	"""Run the full training loop (blocking). Call in a background thread/task."""
	global _global_status, _stop_requested
	_stop_requested = False
	_global_status = TrainLoopStatus(
		running=True,
		current_model=config.model_path,
		requested_device=config.device,
	)
	
	for i in range(config.max_iterations):
		if not train_loop_iteration(config, status_callback):
			break
	
	_global_status.running = False
	if not _global_status.error and not _stop_requested:
		_notify("训练循环结束", status_callback)

