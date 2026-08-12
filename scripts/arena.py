#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Deterministic Arena and sequential promotion evaluation for Xiangqi."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from statistics import NormalDist
from typing import Callable, Dict, List, Optional, Sequence, Tuple

# Add parent directory to path when this file is run as a script.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xq import GameState, constants as C


Policy = Callable[[GameState], object]
OpeningMove = Tuple[int, int]


@dataclass(frozen=True)
class Opening:
    """A stable opening prefix represented by source/destination squares."""

    opening_id: str
    moves: Tuple[OpeningMove, ...] = ()

    def __post_init__(self) -> None:
        opening_id = str(self.opening_id).strip()
        if not opening_id:
            raise ValueError("opening_id must not be empty")
        normalized = tuple((int(move[0]), int(move[1])) for move in self.moves)
        object.__setattr__(self, "opening_id", opening_id)
        object.__setattr__(self, "moves", normalized)


@dataclass(frozen=True)
class OpeningSuite:
    """A versioned, deterministic collection of legal opening prefixes."""

    version: str
    openings: Tuple[Opening, ...]

    def __post_init__(self) -> None:
        version = str(self.version).strip()
        if not version:
            raise ValueError("opening suite version must not be empty")
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "openings", tuple(self.openings))


@dataclass(frozen=True)
class ArenaGameSpec:
    game_number: int
    pair_number: int
    opening: Opening
    a_color: int
    seed: int
    paired: bool = True


@dataclass(frozen=True)
class GateCheckpoint:
    """A cumulative sequential gate checkpoint."""

    games: int
    accept_score: float
    reject_score: Optional[float] = None
    minimum_lower_bound: Optional[float] = None


class ArenaCancelled(RuntimeError):
    pass


# This suite was generated once from sorted legal moves with seed 20260812 and
# then materialized here. Storing coordinates instead of packed Move codes keeps
# it independent of capture/check flag encoding. Every prefix is four plies.
_DEFAULT_OPENING_LINES: Tuple[Tuple[OpeningMove, ...], ...] = (
    ((1, 20), (62, 53), (19, 46), (89, 80)),
    ((27, 36), (70, 69), (25, 52), (69, 67)),
    ((19, 10), (58, 49), (25, 21), (64, 63)),
    ((35, 44), (81, 63), (25, 52), (70, 67)),
    ((7, 24), (64, 65), (31, 40), (65, 74)),
    ((1, 18), (70, 43), (19, 22), (87, 71)),
    ((6, 22), (81, 63), (29, 38), (64, 55)),
    ((25, 21), (86, 76), (21, 66), (62, 53)),
    ((25, 22), (87, 67), (19, 18), (70, 43)),
    ((25, 21), (70, 68), (31, 40), (64, 55)),
    ((29, 38), (70, 65), (19, 24), (64, 37)),
    ((19, 21), (64, 28), (25, 43), (28, 10)),
    ((33, 42), (86, 76), (1, 20), (64, 66)),
    ((19, 37), (82, 63), (33, 42), (62, 53)),
    ((19, 37), (81, 72), (37, 40), (72, 76)),
    ((19, 37), (64, 68), (25, 23), (70, 61)),
    ((19, 37), (81, 63), (2, 22), (70, 34)),
    ((29, 38), (83, 63), (25, 26), (63, 83)),
    ((25, 16), (70, 66), (16, 43), (64, 73)),
    ((25, 43), (70, 68), (19, 20), (68, 70)),
    ((19, 18), (87, 71), (25, 20), (70, 16)),
    ((7, 24), (82, 65), (25, 26), (70, 67)),
    ((25, 23), (64, 28), (35, 44), (70, 67)),
    ((7, 24), (64, 63), (25, 26), (70, 71)),
    ((27, 36), (64, 73), (6, 22), (73, 46)),
    ((19, 22), (70, 71), (25, 70), (60, 51)),
    ((29, 38), (64, 73), (19, 21), (73, 79)),
    ((8, 26), (87, 71), (3, 13), (64, 37)),
    ((19, 55), (64, 67), (31, 40), (87, 71)),
    ((2, 18), (54, 45), (19, 82), (70, 69)),
    ((1, 20), (86, 76), (25, 43), (60, 51)),
    ((8, 26), (64, 46), (4, 13), (81, 63)),
    ((33, 42), (70, 67), (1, 18), (81, 72)),
    ((25, 22), (70, 79), (35, 44), (64, 73)),
    ((35, 44), (89, 71), (4, 13), (70, 34)),
    ((8, 26), (70, 68), (19, 24), (68, 66)),
    ((25, 21), (70, 68), (0, 9), (83, 63)),
    ((2, 22), (62, 53), (19, 10), (87, 67)),
    ((25, 61), (64, 69), (19, 55), (86, 76)),
    ((19, 22), (88, 69), (35, 44), (64, 55)),
    ((19, 18), (64, 46), (25, 61), (70, 7)),
    ((19, 28), (64, 65), (25, 23), (89, 71)),
    ((25, 61), (81, 72), (19, 46), (70, 69)),
    ((25, 88), (89, 88), (5, 13), (56, 47)),
    ((2, 22), (64, 28), (27, 36), (70, 43)),
    ((19, 22), (70, 65), (22, 58), (64, 10)),
    ((25, 52), (62, 53), (6, 22), (70, 7)),
    ((19, 22), (87, 71), (25, 88), (71, 87)),
)

DEFAULT_OPENING_SUITE = OpeningSuite(
    version="shallow-legal-v1",
    openings=tuple(
        Opening(f"opening-{index:03d}", moves)
        for index, moves in enumerate(_DEFAULT_OPENING_LINES, start=1)
    ),
)

DEFAULT_GATE_SCHEDULE: Tuple[GateCheckpoint, ...] = (
    GateCheckpoint(games=16, accept_score=0.65, reject_score=0.35),
    GateCheckpoint(games=32, accept_score=0.60, reject_score=0.40),
    GateCheckpoint(games=96, accept_score=0.55, minimum_lower_bound=0.50),
)


def opening_state(opening: Opening) -> GameState:
    """Validate and replay an opening, returning its independent game state."""

    state = GameState()
    state.setup_starting_position()
    for ply, (from_sq, to_sq) in enumerate(opening.moves, start=1):
        legal_moves = state.generate_legal_moves()
        matches = [
            move for move in legal_moves
            if move.from_sq == from_sq and move.to_sq == to_sq
        ]
        if len(matches) != 1:
            raise ValueError(
                f"opening {opening.opening_id!r} has illegal move "
                f"{from_sq}->{to_sq} at ply {ply}"
            )
        state.apply_move(matches[0])
        if state.adjudicate_result() is not None:
            raise ValueError(
                f"opening {opening.opening_id!r} is terminal at ply {ply}"
            )
    return state


def validate_opening_suite(suite: OpeningSuite) -> None:
    if not suite.openings:
        raise ValueError("opening suite must contain at least one opening")
    seen = set()
    for opening in suite.openings:
        if opening.opening_id in seen:
            raise ValueError(f"duplicate opening id: {opening.opening_id}")
        seen.add(opening.opening_id)
        opening_state(opening)


def opening_suite_hash(suite: OpeningSuite) -> str:
    payload = {
        "version": suite.version,
        "openings": [
            {"id": opening.opening_id, "moves": opening.moves}
            for opening in suite.openings
        ],
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_paired_game_schedule(
    n_games: int,
    opening_suite: OpeningSuite = DEFAULT_OPENING_SUITE,
    seed: int = 0,
) -> List[ArenaGameSpec]:
    """Build a stable schedule; complete pairs always keep adjacent game IDs."""

    if n_games < 0:
        raise ValueError("n_games must be non-negative")
    validate_opening_suite(opening_suite)
    specs: List[ArenaGameSpec] = []
    pair_count = n_games // 2
    for pair_index in range(pair_count):
        opening = opening_suite.openings[pair_index % len(opening_suite.openings)]
        first_game = (pair_index * 2) + 1
        specs.append(ArenaGameSpec(
            game_number=first_game,
            pair_number=pair_index + 1,
            opening=opening,
            a_color=C.RED,
            seed=int(seed) + first_game - 1,
        ))
        specs.append(ArenaGameSpec(
            game_number=first_game + 1,
            pair_number=pair_index + 1,
            opening=opening,
            a_color=C.BLACK,
            seed=int(seed) + first_game,
        ))
    # Preserve the historical ability to request an odd game count. Training
    # gates use even checkpoints, so only ad-hoc callers can receive this
    # explicitly marked unpaired compatibility game.
    if n_games % 2:
        opening = opening_suite.openings[pair_count % len(opening_suite.openings)]
        specs.append(ArenaGameSpec(
            game_number=n_games,
            pair_number=pair_count + 1,
            opening=opening,
            a_color=C.RED,
            seed=int(seed) + n_games - 1,
            paired=False,
        ))
    return specs


def _play_game_detailed(
    policy_func_red: Policy,
    policy_func_black: Policy,
    max_moves: int = 200,
    verbose: bool = False,
    initial_state: Optional[GameState] = None,
    strict: bool = False,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict:
    state = initial_state.clone() if initial_state is not None else GameState()
    if initial_state is None:
        state.setup_starting_position()

    move_history: List[Dict] = []
    opening_plies = max(0, len(state.history) - 1)
    move_count = opening_plies
    fallbacks = 0
    while move_count < max_moves:
        if should_stop is not None and should_stop():
            raise ArenaCancelled("Arena game cancelled")
        legal_moves = state.generate_legal_moves()
        result_name, cause = state.adjudicate_result_with_cause(legal_moves)
        if result_name is not None:
            result = 1 if result_name == "red_win" else -1 if result_name == "black_win" else 0
            return {
                "result": result,
                "cause": cause or "unknown",
                "move_history": move_history,
                "plies": move_count,
                "fallbacks": fallbacks,
            }

        policy_func = policy_func_red if state.side_to_move == C.RED else policy_func_black
        try:
            move = policy_func(state)
        except Exception:
            if strict:
                raise
            move = None
        if move is None or move not in legal_moves:
            if strict:
                raise RuntimeError(f"policy returned an illegal move for side {state.side_to_move}")
            if verbose:
                print(f"Invalid move from {state.side_to_move}, using first legal move")
            move = legal_moves[0]
            fallbacks += 1

        move_history.append({
            "move_count": move_count,
            "side": state.side_to_move,
            "from_sq": move.from_sq,
            "to_sq": move.to_sq,
            "move_id": int(move),
        })
        state.apply_move(move)
        move_count += 1

    return {
        "result": 0,
        "cause": "move_limit",
        "move_history": move_history,
        "plies": move_count,
        "fallbacks": fallbacks,
    }


def play_game(
    policy_func_red: Policy,
    policy_func_black: Policy,
    max_moves: int = 200,
    verbose: bool = False,
) -> Tuple[int, List[Dict]]:
    """Play one game while retaining the historical two-item return value."""

    result = _play_game_detailed(
        policy_func_red,
        policy_func_black,
        max_moves=max_moves,
        verbose=verbose,
    )
    return int(result["result"]), list(result["move_history"])


def calculate_elo(scores: List[float], n_games: int) -> Tuple[float, float]:
    if n_games == 0:
        return 0.0, 0.5
    mean_score = sum(scores) / n_games
    bounded_score = max(min(mean_score, 0.99), 0.01)
    elo_diff = -400 * math.log10(1 / bounded_score - 1)
    return elo_diff, mean_score


class _ArenaPolicyPool:
    """Own shared batched evaluators while policies remain game-local."""

    def __init__(
        self,
        engine_a: str,
        engine_b: str,
        model_a: Optional[str],
        model_b: Optional[str],
        params_a: Dict,
        params_b: Dict,
        workers: int,
    ) -> None:
        self.engines = {"A": engine_a, "B": engine_b}
        self.models = {"A": model_a, "B": model_b}
        self.params = {"A": dict(params_a), "B": dict(params_b)}
        self.evaluators: Dict[str, object] = {}
        for label in ("A", "B"):
            if self.engines[label] != "mcts_nn":
                continue
            model_path = self.models[label]
            strict = bool(self.params[label].get("strict_model", False))
            if not model_path or not os.path.exists(model_path):
                if strict:
                    raise FileNotFoundError(f"Model not found: {model_path}")
                continue
            try:
                from xq.device import resolve_torch_device
                from xq.evaluator import BatchedNeuralEvaluator

                device = resolve_torch_device(self.params[label].get("device", "auto"))
                batch_size = int(self.params[label].get("inference_batch_size", max(1, workers)))
                wait_ms = float(self.params[label].get("inference_wait_ms", 1.0))
                self.evaluators[label] = BatchedNeuralEvaluator.from_path(
                    model_path,
                    device,
                    max_batch_size=batch_size,
                    max_wait_ms=wait_ms,
                )
            except Exception as exc:
                if strict:
                    self.close()
                    raise RuntimeError(f"Failed to load model {model_path}: {exc}") from exc
                print(f"Failed to load model {model_path}: {exc}")
                print("Falling back to random policy")

    def policy(self, label: str, seed: int) -> Policy:
        params = dict(self.params[label])
        params["seed"] = int(seed)
        # Arena is deterministic even if a caller supplies self-play settings.
        params["add_root_noise"] = False
        params["tau"] = 0.0
        evaluator = self.evaluators.get(label)
        if self.engines[label] == "mcts_nn" and evaluator is None:
            rng = random.Random(seed)

            def fallback(state: GameState):
                moves = state.generate_legal_moves()
                return rng.choice(moves) if moves else None

            return fallback
        return create_policy_func(
            self.engines[label],
            self.models[label],
            params,
            evaluator=evaluator,
        )

    def close(self) -> None:
        for evaluator in self.evaluators.values():
            evaluator.close()
        self.evaluators.clear()


class _ArenaRunner:
    def __init__(
        self,
        engine_a: str,
        engine_b: str,
        model_a: Optional[str],
        model_b: Optional[str],
        params_a: Dict,
        params_b: Dict,
        n_games: int,
        workers: int,
        seed: int,
        opening_suite: OpeningSuite,
        max_moves: int,
        verbose: bool,
        strict: bool,
        should_stop: Optional[Callable[[], bool]],
    ) -> None:
        if workers <= 0:
            raise ValueError("workers must be positive")
        if max_moves <= 0:
            raise ValueError("max_moves must be positive")
        self.engine_a = engine_a
        self.engine_b = engine_b
        self.model_a = model_a
        self.model_b = model_b
        self.params_a = dict(params_a)
        self.params_b = dict(params_b)
        self.workers = workers
        self.opening_suite = opening_suite
        self.opening_hash = opening_suite_hash(opening_suite)
        self.max_moves = max_moves
        self.verbose = verbose
        self.strict = strict or bool(params_a.get("strict_model")) or bool(params_b.get("strict_model"))
        self.should_stop = should_stop
        self.specs = build_paired_game_schedule(n_games, opening_suite, seed)
        self.policy_pool = _ArenaPolicyPool(
            engine_a,
            engine_b,
            model_a,
            model_b,
            self.params_a,
            self.params_b,
            workers,
        )

    def close(self) -> None:
        self.policy_pool.close()

    def _run_one(self, spec: ArenaGameSpec) -> Dict:
        started = time.perf_counter()
        state = opening_state(spec.opening)
        if len(spec.opening.moves) >= self.max_moves:
            raise ValueError(
                f"max_moves={self.max_moves} does not extend opening {spec.opening.opening_id}"
            )
        policy_a = self.policy_pool.policy("A", spec.seed * 2)
        policy_b = self.policy_pool.policy("B", (spec.seed * 2) + 1)
        if spec.a_color == C.RED:
            red_policy, black_policy = policy_a, policy_b
            red_label, black_label = "A", "B"
        else:
            red_policy, black_policy = policy_b, policy_a
            red_label, black_label = "B", "A"
        detail = _play_game_detailed(
            red_policy,
            black_policy,
            max_moves=self.max_moves,
            verbose=self.verbose,
            initial_state=state,
            strict=self.strict,
            should_stop=self.should_stop,
        )
        result = int(detail["result"])
        if result == 0:
            score_a = 0.5
            outcome = "Draw"
        else:
            a_won = (result == 1 and spec.a_color == C.RED) or (
                result == -1 and spec.a_color == C.BLACK
            )
            score_a = 1.0 if a_won else 0.0
            outcome = "A wins" if a_won else "B wins"
        return {
            "game_number": spec.game_number,
            "pair_number": spec.pair_number,
            "paired": spec.paired,
            "opening_suite_version": self.opening_suite.version,
            "opening_suite_hash": self.opening_hash,
            "opening_id": spec.opening.opening_id,
            "opening_plies": len(spec.opening.moves),
            "seed": spec.seed,
            "red": red_label,
            "black": black_label,
            "result": result,
            "result_cause": detail["cause"],
            "outcome": outcome,
            "score_a": score_a,
            # Keep the historical `moves` integer while also exposing total plies.
            "moves": int(detail["plies"]) - len(spec.opening.moves),
            "plies": int(detail["plies"]),
            "fallbacks": int(detail["fallbacks"]),
            "duration_seconds": time.perf_counter() - started,
        }

    def run_specs(self, specs: Sequence[ArenaGameSpec]) -> List[Dict]:
        if not specs:
            return []
        worker_count = min(self.workers, len(specs))
        if worker_count == 1:
            results = [self._run_one(spec) for spec in specs]
        else:
            with ThreadPoolExecutor(max_workers=worker_count, thread_name_prefix="arena-game") as executor:
                # executor.map preserves input order even when games finish out of order.
                results = list(executor.map(self._run_one, specs))
        return sorted(results, key=lambda game: int(game["game_number"]))


def _aggregate_arena_result(
    engine_a: str,
    engine_b: str,
    model_a: Optional[str],
    model_b: Optional[str],
    games: Sequence[Dict],
    opening_suite: OpeningSuite,
    workers: int,
) -> Dict:
    game_results = sorted(games, key=lambda game: int(game["game_number"]))
    scores_a = [float(game["score_a"]) for game in game_results]
    n_games = len(game_results)
    elo_diff, win_rate = calculate_elo(scores_a, n_games)
    return {
        "engine_a": engine_a,
        "engine_b": engine_b,
        "model_a": model_a,
        "model_b": model_b,
        "n_games": n_games,
        "elo_diff": elo_diff,
        "win_rate": win_rate,
        "wins": sum(score == 1.0 for score in scores_a),
        "draws": sum(score == 0.5 for score in scores_a),
        "losses": sum(score == 0.0 for score in scores_a),
        "scores": scores_a,
        "games": game_results,
        "opening_suite_version": opening_suite.version,
        "opening_suite_hash": opening_suite_hash(opening_suite),
        "workers": min(max(1, workers), max(1, n_games)),
        "timestamp": datetime.now().isoformat(),
    }


def arena(
    engine_a: str,
    engine_b: str,
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
    params_a: Optional[Dict] = None,
    params_b: Optional[Dict] = None,
    n_games: int = 20,
    verbose: bool = False,
    workers: int = 8,
    opening_suite: Optional[OpeningSuite] = None,
    seed: int = 0,
    max_moves: int = 200,
    strict: bool = False,
    should_stop: Optional[Callable[[], bool]] = None,
) -> Dict:
    """Run a color-paired Arena while retaining the legacy result schema."""

    suite = opening_suite or DEFAULT_OPENING_SUITE
    runner = _ArenaRunner(
        engine_a,
        engine_b,
        model_a,
        model_b,
        params_a or {},
        params_b or {},
        n_games,
        workers,
        seed,
        suite,
        max_moves,
        verbose,
        strict,
        should_stop,
    )
    try:
        games = runner.run_specs(runner.specs)
    finally:
        runner.close()
    return _aggregate_arena_result(
        engine_a,
        engine_b,
        model_a,
        model_b,
        games,
        suite,
        workers,
    )


def _validate_gate_schedule(schedule: Sequence[GateCheckpoint]) -> Tuple[GateCheckpoint, ...]:
    normalized = tuple(schedule)
    if not normalized:
        raise ValueError("gate schedule must contain at least one checkpoint")
    previous_games = 0
    for checkpoint in normalized:
        if checkpoint.games <= previous_games or checkpoint.games % 2:
            raise ValueError("gate checkpoints must be positive, even, and strictly increasing")
        if not 0.0 <= checkpoint.accept_score <= 1.0:
            raise ValueError("accept_score must be between zero and one")
        if checkpoint.reject_score is not None:
            if not 0.0 <= checkpoint.reject_score <= checkpoint.accept_score:
                raise ValueError("reject_score must be between zero and accept_score")
        if checkpoint.minimum_lower_bound is not None:
            if not 0.0 <= checkpoint.minimum_lower_bound <= 1.0:
                raise ValueError("minimum_lower_bound must be between zero and one")
        previous_games = checkpoint.games
    return normalized


def one_sided_lower_confidence_bound(
    scores: Sequence[float],
    confidence_level: float = 0.95,
) -> float:
    """Return a deterministic normal lower bound for bounded game scores."""

    if not 0.5 < confidence_level < 1.0:
        raise ValueError("confidence_level must be between 0.5 and 1.0")
    values = [float(score) for score in scores]
    if not values:
        return 0.0
    if any(score < 0.0 or score > 1.0 for score in values):
        raise ValueError("scores must be between zero and one")
    mean = statistics.fmean(values)
    if len(values) < 2:
        return max(0.0, min(1.0, mean))
    standard_error = statistics.stdev(values) / math.sqrt(len(values))
    z_score = NormalDist().inv_cdf(confidence_level)
    return max(0.0, min(1.0, mean - (z_score * standard_error)))


def evaluate_sequential_gate(
    scores: Sequence[float],
    schedule: Sequence[GateCheckpoint] = DEFAULT_GATE_SCHEDULE,
    confidence_level: float = 0.95,
) -> Dict:
    """Purely evaluate cumulative evidence without scheduling or side effects."""

    checkpoints = _validate_gate_schedule(schedule)
    values = [float(score) for score in scores]
    if any(score < 0.0 or score > 1.0 for score in values):
        raise ValueError("scores must be between zero and one")
    evaluated: List[Dict] = []
    decision = "continue"
    reason = "awaiting_checkpoint"
    deciding_checkpoint: Optional[int] = None
    for index, checkpoint in enumerate(checkpoints):
        if len(values) < checkpoint.games:
            break
        evidence = values[:checkpoint.games]
        score = statistics.fmean(evidence)
        lower_bound = one_sided_lower_confidence_bound(evidence, confidence_level)
        record = {
            "games": checkpoint.games,
            "score": score,
            "lower_confidence_bound": lower_bound,
            "accept_score": checkpoint.accept_score,
            "reject_score": checkpoint.reject_score,
            "minimum_lower_bound": checkpoint.minimum_lower_bound,
        }
        evaluated.append(record)
        lower_bound_passes = (
            checkpoint.minimum_lower_bound is None
            or lower_bound > checkpoint.minimum_lower_bound
        )
        if score >= checkpoint.accept_score and lower_bound_passes:
            decision = "promote"
            reason = "accept_threshold"
            deciding_checkpoint = checkpoint.games
            break
        if checkpoint.reject_score is not None and score <= checkpoint.reject_score:
            decision = "reject"
            reason = "reject_threshold"
            deciding_checkpoint = checkpoint.games
            break
        if index == len(checkpoints) - 1:
            decision = "reject"
            reason = "final_evidence_insufficient"
            deciding_checkpoint = checkpoint.games
            break
        reason = "awaiting_next_checkpoint"

    next_checkpoint = next(
        (checkpoint.games for checkpoint in checkpoints if checkpoint.games > len(values)),
        None,
    )
    return {
        "decision": decision,
        "reason": reason,
        "games": len(values),
        "deciding_checkpoint": deciding_checkpoint,
        "next_checkpoint": next_checkpoint if decision == "continue" else None,
        "confidence_level": confidence_level,
        "evaluated_checkpoints": evaluated,
    }


def sequential_arena(
    engine_a: str,
    engine_b: str,
    model_a: Optional[str] = None,
    model_b: Optional[str] = None,
    params_a: Optional[Dict] = None,
    params_b: Optional[Dict] = None,
    schedule: Sequence[GateCheckpoint] = DEFAULT_GATE_SCHEDULE,
    confidence_level: float = 0.95,
    verbose: bool = False,
    workers: int = 8,
    opening_suite: Optional[OpeningSuite] = None,
    seed: int = 0,
    max_moves: int = 200,
    strict: bool = True,
    should_stop: Optional[Callable[[], bool]] = None,
    checkpoint_callback: Optional[Callable[[Dict], None]] = None,
) -> Dict:
    """Run only the additional paired games required at each checkpoint.

    ``checkpoint_callback`` is invoked synchronously after each cumulative
    checkpoint has finished and its gate has been evaluated.  Each callback
    receives an independent, strictly JSON-serializable snapshot using the
    same aggregate shape as the final result, including completed ``games``
    and the cumulative ``gate`` evidence.
    """

    checkpoints = _validate_gate_schedule(schedule)
    suite = opening_suite or DEFAULT_OPENING_SUITE
    maximum_games = checkpoints[-1].games
    runner = _ArenaRunner(
        engine_a,
        engine_b,
        model_a,
        model_b,
        params_a or {},
        params_b or {},
        maximum_games,
        workers,
        seed,
        suite,
        max_moves,
        verbose,
        strict,
        should_stop,
    )
    games: List[Dict] = []
    gate = evaluate_sequential_gate([], checkpoints, confidence_level)
    try:
        for checkpoint in checkpoints:
            games.extend(runner.run_specs(runner.specs[len(games):checkpoint.games]))
            games.sort(key=lambda game: int(game["game_number"]))
            gate = evaluate_sequential_gate(
                [float(game["score_a"]) for game in games],
                checkpoints,
                confidence_level,
            )
            if checkpoint_callback is not None:
                snapshot = _aggregate_arena_result(
                    engine_a,
                    engine_b,
                    model_a,
                    model_b,
                    games,
                    suite,
                    workers,
                )
                snapshot["decision"] = gate["decision"]
                snapshot["gate"] = gate
                # Detach the callback payload from mutable in-memory results
                # and prove that persistence can use strict JSON directly.
                checkpoint_callback(
                    json.loads(json.dumps(snapshot, ensure_ascii=False, allow_nan=False))
                )
            if gate["decision"] != "continue":
                break
    finally:
        runner.close()
    result = _aggregate_arena_result(
        engine_a,
        engine_b,
        model_a,
        model_b,
        games,
        suite,
        workers,
    )
    result["decision"] = gate["decision"]
    result["gate"] = gate
    return result


def create_policy_func(
    engine: str,
    model_path: Optional[str],
    params: Dict,
    evaluator=None,
) -> Policy:
    """Create a deterministic Arena move policy."""

    if engine == "random":
        rng = random.Random(params.get("seed"))

        def policy(state: GameState):
            moves = state.generate_legal_moves()
            return rng.choice(moves) if moves else None

        return policy

    if engine == "alphabeta":
        from xq.search.alpha_beta import TranspositionTable, alphabeta_search

        depth = int(params.get("depth", 3))
        table = TranspositionTable(size_mb=256)

        def policy(state: GameState):
            _, best_move = alphabeta_search(state, depth=depth, tt=table)
            return best_move

        return policy

    if engine == "mcts":
        from xq.mcts import MCTS

        simulations = int(params.get("sims", 200))
        mcts = MCTS()

        def simple_policy_fn(state: GameState, legal_actions):
            priors = {int(action): 1.0 for action in legal_actions}
            score = sum(
                C.MATERIAL_VALUES.get(abs(piece), 0) * (1 if piece > 0 else -1)
                for piece in state.board
                if piece != 0
            )
            point_of_view = score if state.side_to_move == C.RED else -score
            return priors, float(math.tanh(point_of_view / 2000.0))

        simple_policy_fn.accepts_legal_actions = True

        def policy(state: GameState):
            root = mcts.run(
                state,
                simple_policy_fn,
                num_simulations=simulations,
                add_root_noise=False,
            )
            probabilities = mcts.action_probs(root, tau=0.0)
            if probabilities:
                best_index = max(probabilities.items(), key=lambda item: item[1])[0]
                return root.moves.get(best_index)
            return None

        return policy

    if engine == "mcts_nn":
        from xq.device import resolve_torch_device
        from xq.evaluator import NeuralEvaluator
        from xq.mcts import MCTS

        strict_model = bool(params.get("strict_model", False))
        owned_evaluator = evaluator
        if owned_evaluator is None:
            device = resolve_torch_device(params.get("device", "auto"))
            if model_path and os.path.exists(model_path):
                try:
                    owned_evaluator = NeuralEvaluator.from_path(model_path, device)
                except Exception as exc:
                    if strict_model:
                        raise RuntimeError(f"Failed to load model {model_path}: {exc}") from exc
            elif strict_model:
                raise FileNotFoundError(f"Model not found: {model_path}")
        if owned_evaluator is None:
            return create_policy_func("random", None, params)

        simulations = int(params.get("sims", 200))
        mcts = MCTS()

        def policy(state: GameState):
            root = mcts.run(
                state,
                owned_evaluator,
                num_simulations=simulations,
                add_root_noise=False,
            )
            probabilities = mcts.action_probs(root, tau=0.0)
            if probabilities:
                best_index = max(probabilities.items(), key=lambda item: item[1])[0]
                return root.moves.get(best_index)
            return None

        policy.evaluator = owned_evaluator
        return policy

    raise ValueError(f"Unknown engine type: {engine}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Arena/ELO evaluation for Xiangqi")
    parser.add_argument("--engine-a", default="random", choices=["random", "alphabeta", "mcts", "mcts_nn"])
    parser.add_argument("--engine-b", default="random", choices=["random", "alphabeta", "mcts", "mcts_nn"])
    parser.add_argument("--model-a", type=str, default=None)
    parser.add_argument("--model-b", type=str, default=None)
    parser.add_argument("--depth-a", type=int, default=3)
    parser.add_argument("--depth-b", type=int, default=3)
    parser.add_argument("--sims-a", type=int, default=200)
    parser.add_argument("--sims-b", type=int, default=200)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-moves", type=int, default=200)
    parser.add_argument("--output", type=str, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    params_a = {"depth": args.depth_a, "sims": args.sims_a, "device": args.device}
    params_b = {"depth": args.depth_b, "sims": args.sims_b, "device": args.device}
    results = arena(
        engine_a=args.engine_a,
        engine_b=args.engine_b,
        model_a=args.model_a,
        model_b=args.model_b,
        params_a=params_a,
        params_b=params_b,
        n_games=args.games,
        verbose=args.verbose,
        workers=args.workers,
        seed=args.seed,
        max_moves=args.max_moves,
    )

    print("=" * 60)
    print("Arena/ELO Evaluation")
    print(f"Player A: {args.engine_a}")
    print(f"Player B: {args.engine_b}")
    print(f"Games: {results['n_games']}")
    print(f"Wins/Draws/Losses: {results['wins']}/{results['draws']}/{results['losses']}")
    print(f"Score: {results['win_rate'] * 100:.2f}%")
    print(f"ELO Difference: {results['elo_diff']:+.1f} (A - B)")
    print("=" * 60)

    if args.output:
        os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as output_file:
            json.dump(results, output_file, indent=2, ensure_ascii=False)
        print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
