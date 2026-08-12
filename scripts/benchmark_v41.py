#!/usr/bin/env python3
"""Read-only v4.1 self-play throughput benchmark.

The command loads an existing checkpoint and keeps every generated game in
memory.  It never writes replay data, checkpoints, or training status.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict


sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@dataclass(frozen=True)
class BenchmarkConfig:
	model: str
	device: str = "cuda"
	backend: str = "process"
	workers: int = 6
	batch: int = 8
	wait_ms: float = 1.0
	games: int = 4
	sims: int = 2
	max_moves: int = 4
	seed: int = 20260812
	request_timeout_s: float = 60.0
	startup_timeout_s: float = 30.0
	shutdown_timeout_s: float = 10.0

	def validate(self) -> "BenchmarkConfig":
		if not os.path.isfile(self.model):
			raise FileNotFoundError(f"checkpoint does not exist: {self.model}")
		if self.backend not in ("thread", "process"):
			raise ValueError("backend must be 'thread' or 'process'")
		if self.workers <= 0 or self.batch <= 0 or self.games <= 0:
			raise ValueError("workers, batch, and games must be positive")
		if self.wait_ms < 0 or self.sims < 0 or self.max_moves <= 0:
			raise ValueError("wait must be non-negative; sims/max-moves must be valid")
		if min(self.request_timeout_s, self.startup_timeout_s, self.shutdown_timeout_s) <= 0:
			raise ValueError("timeouts must be positive")
		return self


def _file_sha256(path: str) -> str:
	digest = hashlib.sha256()
	with open(path, "rb") as checkpoint_file:
		for chunk in iter(lambda: checkpoint_file.read(1024 * 1024), b""):
			digest.update(chunk)
	return digest.hexdigest()


def _gpu_info(torch: Any, device: Any) -> Dict[str, Any]:
	info: Dict[str, Any] = {
		"cuda_available": bool(torch.cuda.is_available()),
		"cuda_device_count": int(torch.cuda.device_count()),
		"torch_cuda_version": torch.version.cuda,
		"active": device.type == "cuda",
	}
	if device.type == "cuda":
		index = 0 if device.index is None else int(device.index)
		properties = torch.cuda.get_device_properties(index)
		info.update(
			{
				"index": index,
				"name": torch.cuda.get_device_name(index),
				"compute_capability": f"{properties.major}.{properties.minor}",
				"total_memory_mb": round(properties.total_memory / (1024 ** 2), 2),
			}
		)
	return info


def run_benchmark(config: BenchmarkConfig) -> Dict[str, Any]:
	config = config.validate()
	import torch

	from xq.device import describe_torch_device, resolve_torch_device
	from xq.evaluator import BatchedNeuralEvaluator, EvaluatorMetrics, NeuralEvaluator
	from xq.policy import move_index
	from xq.process_selfplay import ProcessSelfPlayOptions
	from xq.selfplay import SelfPlayConfig, iter_self_play_games
	from xq.state import GameState

	device = resolve_torch_device(config.device)
	direct = NeuralEvaluator.from_path(config.model, device)
	# Warm up model/device outside the measured region. This also verifies that
	# the checkpoint and requested device are actually usable.
	state = GameState()
	state.setup_starting_position()
	legal_actions = [move_index(move.from_sq, move.to_sq) for move in state.generate_legal_moves()]
	direct(state, legal_actions)
	if device.type == "cuda":
		torch.cuda.synchronize(device)
		torch.cuda.reset_peak_memory_stats(device)
	direct.metrics = EvaluatorMetrics()

	evaluator: Any = direct
	if config.backend == "thread":
		evaluator = BatchedNeuralEvaluator(
			direct,
			max_batch_size=config.batch,
			max_wait_ms=config.wait_ms,
			request_timeout_s=config.request_timeout_s,
		)

	selfplay_config = SelfPlayConfig(
		engine="mcts_nn",
		sims=config.sims,
		max_moves=config.max_moves,
		tau_moves=min(30, config.max_moves),
		tau_start=1.0,
		tau_final=0.25,
		model_path=config.model,
		allow_model_fallback=False,
		device=str(device),
		network_version=direct.network_version,
		store_planes=True,
		store_pi=True,
	)
	process_options = ProcessSelfPlayOptions(
		max_batch_size=config.batch,
		max_wait_ms=config.wait_ms,
		request_timeout_s=config.request_timeout_s,
		startup_timeout_s=config.startup_timeout_s,
		shutdown_timeout_s=config.shutdown_timeout_s,
		base_seed=config.seed,
	)
	effective_backend = []
	random.seed(config.seed)
	games = []
	started = time.perf_counter()
	try:
		games = list(
			iter_self_play_games(
				selfplay_config,
				config.games,
				policy_fn=evaluator,
				workers=config.workers,
				backend=config.backend,
				process_options=process_options,
				on_backend=effective_backend.append,
			)
		)
		if device.type == "cuda":
			torch.cuda.synchronize(device)
		wall_seconds = time.perf_counter() - started
		metrics = evaluator.snapshot_metrics()
		positions = sum(len(game.get("records", ())) for game in games)
		causes = Counter(str(game.get("result_cause") or "unknown") for game in games)
		results = Counter(str(int(game.get("result", 0))) for game in games)
		active_device, device_name = describe_torch_device(device)
		gpu = _gpu_info(torch, device)
		if device.type == "cuda":
			gpu["peak_memory_allocated_mb"] = round(
				torch.cuda.max_memory_allocated(device) / (1024 ** 2), 2
			)
		return {
			"schema_version": 1,
			"timestamp_utc": datetime.now(timezone.utc).isoformat(),
			"read_only": True,
			"model": {
				"path": os.path.abspath(config.model),
				"sha256": _file_sha256(config.model),
				"network_version": direct.network_version,
				"generation": direct.generation,
			},
			"environment": {
				"python": sys.version.split()[0],
				"torch": torch.__version__,
				"requested_device": config.device,
				"active_device": active_device,
				"device_name": device_name,
			},
			"gpu": gpu,
			"config": {
				"backend": config.backend,
				"effective_backend": effective_backend[-1] if effective_backend else config.backend,
				"workers": config.workers,
				"batch": config.batch,
				"wait_ms": config.wait_ms,
				"games": config.games,
				"sims": config.sims,
				"max_moves": config.max_moves,
				"seed": config.seed,
			},
			"result": {
				"wall_seconds": wall_seconds,
				"games_completed": len(games),
				"positions": positions,
				"positions_per_second": positions / max(wall_seconds, 1e-9),
				"games_per_hour": len(games) * 3600.0 / max(wall_seconds, 1e-9),
				"result_causes": dict(sorted(causes.items())),
				"results": dict(sorted(results.items())),
			},
			"evaluator_metrics": metrics,
		}
	finally:
		evaluator.close()


def build_parser() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Benchmark v4.1 self-play without writing training data")
	parser.add_argument("--model", required=True, help="Existing wrapped checkpoint")
	parser.add_argument("--device", default="cuda", help="cpu, cuda, cuda:<index>, or auto")
	parser.add_argument("--backend", choices=("thread", "process"), default="process")
	parser.add_argument("--workers", type=int, default=6)
	parser.add_argument("--batch", type=int, default=8, help="Maximum inference batch")
	parser.add_argument("--wait-ms", "--wait", dest="wait_ms", type=float, default=1.0)
	parser.add_argument("--games", type=int, default=4)
	parser.add_argument("--sims", type=int, default=2)
	parser.add_argument("--max-moves", type=int, default=4)
	parser.add_argument("--seed", type=int, default=20260812)
	parser.add_argument("--request-timeout-s", type=float, default=60.0)
	parser.add_argument("--startup-timeout-s", type=float, default=30.0)
	parser.add_argument("--shutdown-timeout-s", type=float, default=10.0)
	parser.add_argument("--indent", type=int, default=2, help="JSON indentation (0 for compact)")
	return parser


def main() -> int:
	args = build_parser().parse_args()
	config = BenchmarkConfig(
		model=args.model,
		device=args.device,
		backend=args.backend,
		workers=args.workers,
		batch=args.batch,
		wait_ms=args.wait_ms,
		games=args.games,
		sims=args.sims,
		max_moves=args.max_moves,
		seed=args.seed,
		request_timeout_s=args.request_timeout_s,
		startup_timeout_s=args.startup_timeout_s,
		shutdown_timeout_s=args.shutdown_timeout_s,
	)
	result = run_benchmark(config)
	print(json.dumps(result, ensure_ascii=False, indent=(args.indent or None), sort_keys=True))
	return 0


if __name__ == "__main__":
	raise SystemExit(main())

