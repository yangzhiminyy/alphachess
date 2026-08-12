from __future__ import annotations

import json
import math
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Tuple

from . import constants as C
from .state import GameState
from .mcts import MCTS


PolicyFn = Callable[[GameState], Tuple[List[float], float]]


def default_policy_fn() -> PolicyFn:
	def _pf(state: GameState, legal_actions=None):
		# MCTS already owns the legal list, so keep the baseline prior sparse too.
		p = {int(action): 1.0 for action in (legal_actions or ())}
		# simple material value
		score = 0
		weights = {
			C.PT_PAWN: 100,
			C.PT_CANNON: 450,
			C.PT_KNIGHT: 450,
			C.PT_BISHOP: 250,
			C.PT_ADVISOR: 250,
			C.PT_ROOK: 900,
			C.PT_KING: 10000,
		}
		for pce in state.board:
			if pce == 0:
				continue
			v = weights[C.piece_type(pce)]
			score += v if pce > 0 else -v
		pov = score if state.side_to_move == C.RED else -score
		val = math.tanh(pov / 2000.0)
		return p, float(val)

	_pf.accepts_legal_actions = True
	return _pf


@dataclass
class SelfPlayConfig:
	engine: str = "mcts"  # "mcts" or "mcts_nn"
	sims: int = 200
	max_moves: int = 512
	tau_moves: int = 30  # use high temperature for first N moves
	tau_start: float = 1.0
	tau_final: float = 0.25
	resign_threshold: Optional[float] = None  # not used in baseline
	model_path: Optional[str] = None
	allow_model_fallback: bool = True
	device: str = "auto"
	network_version: str = "legacy"
	should_stop: Optional[Callable[[], bool]] = None
	# payload size controls
	store_planes: bool = True
	store_pi: bool = True


def temperature_distribution(probs: Dict[int, float], tau: float) -> Dict[int, float]:
	"""Apply temperature once to a normalized visit distribution."""
	if not probs:
		return {}
	if tau <= 1e-6:
		best = max(probs.items(), key=lambda kv: kv[1])[0]
		return {key: 1.0 if key == best else 0.0 for key in probs}
	weights = {k: (v ** (1.0 / tau)) for k, v in probs.items()}
	s = sum(weights.values())
	if s <= 0:
		uniform = 1.0 / len(probs)
		return {key: uniform for key in probs}
	return {key: weight / s for key, weight in weights.items()}


def _sample_distribution(probs: Dict[int, float]) -> int:
	keys = list(probs)
	return random.choices(keys, weights=[probs[key] for key in keys], k=1)[0]


def _result_value(state: GameState) -> int:
	res = state.adjudicate_result()
	if res == "red_win":
		return 1
	if res == "black_win":
		return -1
	if res == "draw":
		return 0
	# Ongoing; treat as draw in fallback
	return 0


def self_play_game(config: SelfPlayConfig, policy_fn: Optional[PolicyFn] = None) -> Dict:
	state = GameState()
	state.setup_starting_position()
	mcts = MCTS()
	owned_evaluator = None
	effective_network_version = config.network_version
	if policy_fn is not None:
		effective_network_version = str(getattr(policy_fn, "network_version", effective_network_version))
	elif config.engine == "mcts_nn":
		try:
			from .device import resolve_torch_device
			from .evaluator import NeuralEvaluator

			device = resolve_torch_device(config.device)
			if not config.model_path:
				raise ValueError("neural self-play requires model_path")
			expected = None if config.network_version == "auto" else config.network_version
			owned_evaluator = NeuralEvaluator.from_path(config.model_path, device, expected)
			policy_fn = owned_evaluator
			effective_network_version = owned_evaluator.network_version
		except Exception as exc:
			if not config.allow_model_fallback:
				raise RuntimeError(f"failed to load neural self-play model: {exc}") from exc
			policy_fn = default_policy_fn()
			effective_network_version = "legacy"
	else:
		policy_fn = default_policy_fn()
		if effective_network_version == "auto":
			effective_network_version = "legacy"

	records: List[Dict] = []
	moves_san: List[Dict] = []
	root = None
	aborted = False
	for ply in range(config.max_moves):
		if config.should_stop is not None and config.should_stop():
			aborted = True
			break
		root = mcts.run(state, policy_fn, num_simulations=config.sims, root=root)
		tau = config.tau_start if ply < config.tau_moves else config.tau_final
		visit_policy = mcts.action_probs(root, tau=1.0)
		if not visit_policy:
			break
		sampling_policy = temperature_distribution(visit_policy, tau)
		idx = _sample_distribution(sampling_policy)
		move_obj = root.moves.get(idx)
		if move_obj is None:
			best_idx = max(visit_policy.items(), key=lambda kv: kv[1])[0]
			idx = best_idx
			move_obj = root.moves.get(best_idx)
		if move_obj is None:
			break
		# record training sample from current state's POV
		rec = {
			"player": 1 if state.side_to_move == C.RED else -1,
		}
		if config.store_planes:
			from .nn import observation_planes

			rec["planes"] = observation_planes(state, effective_network_version)
		if config.store_pi:
			rec["pi"] = {str(k): float(v) for k, v in visit_policy.items()}
			rec["legal_actions"] = sorted(int(action) for action in root.moves)
		records.append(rec)
		moves_san.append({"from": move_obj.from_sq, "to": move_obj.to_sq, "move_id": int(move_obj)})
		state.apply_move(move_obj)
		root = root.children.get(idx)
		res = state.adjudicate_result()
		if res is not None:
			break

	# outcome and assign z to each record
	final = _result_value(state)
	_result, terminal_cause = state.adjudicate_result_with_cause()
	if aborted:
		terminal_cause = "stopped"
	elif terminal_cause is None:
		terminal_cause = "move_limit" if len(records) >= config.max_moves else "ongoing"
	for rec in records:
		player = rec["player"]
		rec["z"] = final if player == 1 else -final
		# optionally drop player field
		del rec["player"]

	game = {
		"moves": moves_san,
		"result": final,
		"result_cause": terminal_cause,
		"network_version": effective_network_version,
		"observation_version": 4 if effective_network_version == "v4" else (3 if effective_network_version == "v3" else 1),
		"aborted": aborted,
		"records": records,
	}
	if owned_evaluator is not None:
		owned_evaluator.close()
	return game


def iter_self_play_games(
	config: SelfPlayConfig,
	n_games: int,
	policy_fn: Optional[PolicyFn] = None,
	workers: int = 1,
	*,
	backend: str = "thread",
	process_options=None,
	on_backend: Optional[Callable[[str], None]] = None,
) -> Iterable[Dict]:
	"""Yield completed games using the explicit thread/process backend.

	``auto`` selects spawned actors only when the policy can stay in the parent;
	startup failures fall back to threads, while failures after work starts remain
	fatal so a broken process run is never silently duplicated.
	"""
	if n_games <= 0:
		return
	requested_backend = str(backend or "thread").strip().lower()
	if requested_backend not in ("thread", "process", "auto"):
		raise ValueError("self-play backend must be 'thread', 'process', or 'auto'")
	if requested_backend in ("process", "auto"):
		from .process_selfplay import (
			ProcessSelfPlayOptions,
			ProcessSelfPlayUnavailable,
			iter_process_self_play_games,
			process_backend_compatible,
		)

		use_process = requested_backend == "process" or process_backend_compatible(
			config, policy_fn, workers
		)
		if use_process:
			options = process_options
			if options is None:
				options = ProcessSelfPlayOptions()
			elif isinstance(options, dict):
				options = ProcessSelfPlayOptions(**options)
			if on_backend is not None:
				on_backend("process")
			yielded = False
			try:
				for game in iter_process_self_play_games(
					config,
					n_games,
					policy_fn=policy_fn,
					workers=workers,
					options=options,
				):
					yielded = True
					yield game
				return
			except ProcessSelfPlayUnavailable:
				if requested_backend == "process" or yielded:
					raise
		# ``auto`` reaches here only when process startup was unavailable or
		# the supplied policy is not safe to isolate behind the parent evaluator.
	if on_backend is not None:
		on_backend("thread")
	worker_count = max(1, min(int(workers), n_games))
	if worker_count == 1:
		for game_index in range(n_games):
			game = self_play_game(config, policy_fn=policy_fn)
			game["game_id"] = game_index
			yield game
		return
	with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="alphachess-selfplay") as pool:
		future_to_id = {
			pool.submit(self_play_game, config, policy_fn): game_index for game_index in range(n_games)
		}
		for future in as_completed(future_to_id):
			game = future.result()
			game["game_id"] = future_to_id[future]
			yield game


def save_jsonl(path: str, games: List[Dict]) -> None:
	with open(path, "w", encoding="utf-8") as f:
		for g in games:
			f.write(json.dumps(g, ensure_ascii=False) + "\n")


def append_jsonl_game(path: str, game: Dict) -> None:
	"""Append one durable game, discarding only an incomplete crash tail."""
	payload = (json.dumps(game, ensure_ascii=False) + "\n").encode("utf-8")
	with open(path, "ab+") as replay_file:
		replay_file.seek(0, os.SEEK_END)
		end = replay_file.tell()
		if end > 0:
			replay_file.seek(end - 1)
			if replay_file.read(1) != b"\n":
				# A process interruption may leave only the current game's line.
				position = end - 1
				while position >= 0:
					replay_file.seek(position)
					if replay_file.read(1) == b"\n":
						position += 1
						break
					position -= 1
				replay_file.truncate(max(position, 0))
		replay_file.seek(0, os.SEEK_END)
		replay_file.write(payload)
		replay_file.flush()
		os.fsync(replay_file.fileno())


