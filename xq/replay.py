from __future__ import annotations

import hashlib
import json
import math
import os
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from . import constants as C


REPLAY_STRATA = (
	"decisive",
	"repetition_draw",
	"move_limit_draw",
	"other_draw",
)

DEFAULT_STRATUM_FRACTIONS: Dict[str, float] = {
	"decisive": 0.40,
	"repetition_draw": 0.30,
	"move_limit_draw": 0.15,
	"other_draw": 0.15,
}

_OBSERVATION_CHANNELS = {"legacy": 15, "v3": 18, "v4": 20}
_INTERRUPTED_CAUSES = {"stopped", "ongoing", "interrupted", "aborted", "incomplete"}
_LOW_CONFIDENCE_VALUE_CAUSES = {"move_limit", "unknown", "legacy_draw"}


@dataclass(frozen=True)
class ReplayGame:
	"""One durable replay game with stable provenance and terminal metadata."""

	game_id: str
	source_path: str
	source_line: int
	result: int
	result_cause: str
	network_version: str
	replay_schema_version: int
	records: Tuple[Mapping[str, Any], ...]

	@property
	def length(self) -> int:
		return len(self.records)


@dataclass(frozen=True)
class ReplaySampleRef:
	game_index: int
	record_index: int
	mirrored: bool = False


@dataclass(frozen=True)
class ReplaySelection:
	samples: Tuple[ReplaySampleRef, ...]
	raw_game_counts: Mapping[str, int]
	raw_position_counts: Mapping[str, int]
	sampled_game_counts: Mapping[str, int]
	sampled_position_counts: Mapping[str, int]


@dataclass(frozen=True)
class PreparedReplaySample:
	"""Tensor-ready sparse sample; tensors are constructed only once."""

	game_id: str
	ply: int
	result_cause: str
	planes: torch.Tensor
	actions: torch.Tensor
	probabilities: torch.Tensor
	value: torch.Tensor
	value_weight: torch.Tensor
	mirrored: bool = False


def _replay_paths(data_dir: str, max_files: int) -> List[str]:
	if max_files <= 0 or not os.path.isdir(data_dir):
		return []
	paths = [
		os.path.join(data_dir, name)
		for name in os.listdir(data_dir)
		if name.endswith(".jsonl") and os.path.isfile(os.path.join(data_dir, name))
	]
	paths.sort(key=lambda path: (os.path.getmtime(path), path))
	return paths[-max_files:]


def _derived_game_id(path: str, line_number: int, game: Mapping[str, Any]) -> str:
	explicit = game.get("game_uid")
	if explicit is not None and str(explicit).strip():
		return str(explicit).strip()
	identity = "\0".join(
		(
			os.path.basename(path),
			str(line_number),
			str(game.get("game_id", "")),
			str(game.get("network_version", "legacy")),
		)
	)
	digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()[:24]
	return f"derived-{digest}"


def _result_cause(game: Mapping[str, Any], result: int) -> str:
	cause = str(game.get("result_cause") or "").strip().lower()
	if cause:
		return cause
	if bool(game.get("aborted")):
		return "stopped"
	return "legacy_decisive" if result != 0 else "legacy_draw"


def _validate_game_records(
	records: Sequence[Mapping[str, Any]],
	expected_network_version: Optional[str],
	location: str,
) -> None:
	if expected_network_version is None:
		return
	channels = _OBSERVATION_CHANNELS.get(expected_network_version)
	if channels is None:
		raise ValueError(f"unsupported network version: {expected_network_version}")
	for record_index, record in enumerate(records):
		planes = record.get("planes")
		if not isinstance(planes, list) or len(planes) != channels:
			raise ValueError(
				f"incompatible replay record {location}#{record_index}: "
				f"expected {channels} observation planes"
			)
		if any(not isinstance(plane, list) or len(plane) != C.NUM_SQUARES for plane in planes):
			raise ValueError(f"incompatible replay record {location}#{record_index}: invalid plane shape")


def load_replay_games(
	data_dir: str,
	max_files: int,
	expected_network_version: Optional[str] = None,
) -> List[ReplayGame]:
	"""Load complete games without flattening their records.

	A malformed non-newline-terminated tail is treated as an interrupted append.
	Explicitly stopped/ongoing games are excluded from completed replay.
	"""
	expected = expected_network_version.lower() if expected_network_version else None
	if expected is not None and expected not in _OBSERVATION_CHANNELS:
		raise ValueError(f"unsupported network version: {expected_network_version}")
	games: List[ReplayGame] = []
	for path in _replay_paths(data_dir, max_files):
		with open(path, "r", encoding="utf-8") as replay_file:
			for line_number, line in enumerate(replay_file, 1):
				if not line.strip():
					continue
				try:
					payload = json.loads(line)
				except json.JSONDecodeError as exc:
					if not line.endswith("\n"):
						continue
					raise ValueError(f"invalid replay JSON in {path}:{line_number}") from exc
				if not isinstance(payload, dict):
					raise ValueError(f"invalid replay game in {path}:{line_number}: expected object")
				actual = str(payload.get("network_version") or "legacy").strip().lower()
				if expected is not None and actual != expected:
					raise ValueError(
						f"incompatible replay {path}:{line_number}: network version is "
						f"{actual}, expected {expected}"
					)
				raw_records = payload.get("records", [])
				if not isinstance(raw_records, list):
					raise ValueError(f"invalid replay records in {path}:{line_number}")
				if any(not isinstance(record, dict) for record in raw_records):
					raise ValueError(f"invalid replay record in {path}:{line_number}")
				result = int(payload.get("result", 0))
				cause = _result_cause(payload, result)
				if bool(payload.get("aborted")) or cause in _INTERRUPTED_CAUSES:
					continue
				location = f"{path}:{line_number}"
				_validate_game_records(raw_records, expected, location)
				games.append(
					ReplayGame(
						game_id=_derived_game_id(path, line_number, payload),
						source_path=os.path.normpath(path),
						source_line=line_number,
						result=result,
						result_cause=cause,
						network_version=actual,
						replay_schema_version=int(payload.get("replay_schema_version", 1)),
						records=tuple(raw_records),
					)
				)
	return games


def select_complete_game_window(games: Sequence[ReplayGame], max_positions: int) -> List[ReplayGame]:
	"""Select the newest contiguous complete games under an approximate position cap."""
	if max_positions <= 0:
		return []
	selected_reversed: List[ReplayGame] = []
	positions = 0
	for game in reversed(games):
		if selected_reversed and positions + game.length > max_positions:
			break
		selected_reversed.append(game)
		positions += game.length
		if positions >= max_positions:
			break
	selected_reversed.reverse()
	return selected_reversed


def _stable_bucket(game_id: str, seed: int) -> float:
	digest = hashlib.sha256(f"{seed}:{game_id}".encode("utf-8")).digest()
	return int.from_bytes(digest[:8], "big") / float(1 << 64)


def split_replay_games(
	games: Sequence[ReplayGame],
	validation_fraction: float,
	validation_seed: int,
	allow_legacy_validation: bool = False,
) -> Tuple[List[ReplayGame], List[ReplayGame]]:
	"""Assign whole games to a stable hash partition."""
	if not 0.0 <= validation_fraction <= 1.0:
		raise ValueError("validation_fraction must be between 0 and 1")
	training: List[ReplayGame] = []
	validation: List[ReplayGame] = []
	for game in games:
		eligible = allow_legacy_validation or game.replay_schema_version >= 2
		is_validation = eligible and _stable_bucket(game.game_id, validation_seed) < validation_fraction
		target = validation if is_validation else training
		target.append(game)
	return training, validation


def classify_game(game: ReplayGame) -> str:
	if game.result != 0:
		return "decisive"
	if game.result_cause == "repetition":
		return "repetition_draw"
	if game.result_cause == "move_limit":
		return "move_limit_draw"
	return "other_draw"


def replay_distribution(games: Sequence[ReplayGame]) -> Tuple[Dict[str, int], Dict[str, int]]:
	game_counts = {name: 0 for name in REPLAY_STRATA}
	position_counts = {name: 0 for name in REPLAY_STRATA}
	for game in games:
		stratum = classify_game(game)
		game_counts[stratum] += 1
		position_counts[stratum] += game.length
	return game_counts, position_counts


def _integer_apportion(total: int, weights: Mapping[str, float], order: Sequence[str]) -> Dict[str, int]:
	if total <= 0:
		return {name: 0 for name in order}
	weight_sum = sum(weights[name] for name in order)
	if weight_sum <= 0:
		weights = {name: 1.0 for name in order}
		weight_sum = float(len(order))
	ideals = {name: total * weights[name] / weight_sum for name in order}
	allocation = {name: math.floor(ideals[name]) for name in order}
	remaining = total - sum(allocation.values())
	ranked = sorted(order, key=lambda name: (-(ideals[name] - allocation[name]), order.index(name)))
	for name in ranked[:remaining]:
		allocation[name] += 1
	return allocation


def _bounded_allocation(
	total: int,
	capacities: Mapping[str, int],
	fractions: Mapping[str, float],
) -> Dict[str, int]:
	allocation = {name: 0 for name in REPLAY_STRATA}
	remaining = min(total, sum(max(0, capacities.get(name, 0)) for name in REPLAY_STRATA))
	active = [name for name in REPLAY_STRATA if capacities.get(name, 0) > 0]
	while remaining > 0 and active:
		weights = {name: max(0.0, float(fractions.get(name, 0.0))) for name in active}
		proposed = _integer_apportion(remaining, weights, active)
		added = 0
		for name in active:
			capacity_left = capacities[name] - allocation[name]
			grant = min(capacity_left, proposed[name])
			allocation[name] += grant
			added += grant
		remaining -= added
		active = [name for name in active if allocation[name] < capacities[name]]
		if added == 0 and active:
			# All positive-weight proposals rounded away from the remaining capacity.
			for name in active:
				if remaining <= 0:
					break
				allocation[name] += 1
				remaining -= 1
	return allocation


def sample_game_stratified(
	games: Sequence[ReplayGame],
	total_samples: int,
	max_positions_per_game: int,
	stratum_fractions: Optional[Mapping[str, float]] = None,
	seed: int = 0,
	mirror_probability: float = 0.0,
) -> ReplaySelection:
	"""Select capped positions game-first, then satisfy cause strata without replacement."""
	if total_samples < 0:
		raise ValueError("total_samples must be non-negative")
	if max_positions_per_game <= 0:
		raise ValueError("max_positions_per_game must be positive")
	if not 0.0 <= mirror_probability <= 1.0:
		raise ValueError("mirror_probability must be between 0 and 1")
	fractions = dict(DEFAULT_STRATUM_FRACTIONS if stratum_fractions is None else stratum_fractions)
	unknown = set(fractions).difference(REPLAY_STRATA)
	if unknown:
		raise ValueError(f"unknown replay strata: {sorted(unknown)}")
	if any(float(value) < 0 for value in fractions.values()):
		raise ValueError("replay stratum fractions must be non-negative")

	rng = random.Random(seed)
	pools: Dict[str, List[Tuple[int, List[int]]]] = {name: [] for name in REPLAY_STRATA}
	for game_index, game in enumerate(games):
		indices = list(range(game.length))
		rng.shuffle(indices)
		indices = indices[:max_positions_per_game]
		if indices:
			pools[classify_game(game)].append((game_index, indices))
	for entries in pools.values():
		rng.shuffle(entries)

	capacities = {
		name: sum(len(indices) for _game_index, indices in pools[name])
		for name in REPLAY_STRATA
	}
	allocation = _bounded_allocation(total_samples, capacities, fractions)
	selected: List[ReplaySampleRef] = []
	selected_games: Dict[str, set[int]] = {name: set() for name in REPLAY_STRATA}
	sampled_positions = {name: 0 for name in REPLAY_STRATA}
	for name in REPLAY_STRATA:
		quota = allocation[name]
		entries = pools[name]
		depth = 0
		while quota > 0:
			progress = False
			for game_index, record_indices in entries:
				if depth >= len(record_indices):
					continue
				selected.append(ReplaySampleRef(game_index, record_indices[depth]))
				selected_games[name].add(game_index)
				sampled_positions[name] += 1
				quota -= 1
				progress = True
				if quota <= 0:
					break
			if not progress:
				break
			depth += 1

	rng.shuffle(selected)
	selected = [
		ReplaySampleRef(ref.game_index, ref.record_index, rng.random() < mirror_probability)
		for ref in selected
	]
	raw_games, raw_positions = replay_distribution(games)
	return ReplaySelection(
		samples=tuple(selected),
		raw_game_counts=raw_games,
		raw_position_counts=raw_positions,
		sampled_game_counts={name: len(selected_games[name]) for name in REPLAY_STRATA},
		sampled_position_counts=sampled_positions,
	)


def mirror_square(square: int) -> int:
	if not 0 <= int(square) < C.NUM_SQUARES:
		raise ValueError(f"square out of range: {square}")
	rank, file_index = divmod(int(square), C.FILES)
	return rank * C.FILES + (C.FILES - 1 - file_index)


def mirror_action(action: int) -> int:
	action = int(action)
	if not 0 <= action < C.NUM_SQUARES * C.NUM_SQUARES:
		raise ValueError(f"action out of range: {action}")
	from_square, to_square = divmod(action, C.NUM_SQUARES)
	return mirror_square(from_square) * C.NUM_SQUARES + mirror_square(to_square)


def mirror_planes(planes: torch.Tensor) -> torch.Tensor:
	if planes.ndim != 3 or tuple(planes.shape[-2:]) != (C.RANKS, C.FILES):
		raise ValueError("planes must have shape [channels, 10, 9]")
	return torch.flip(planes, dims=(-1,)).contiguous()


def mirror_sparse_policy(
	actions: torch.Tensor,
	probabilities: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
	if actions.ndim != 1 or probabilities.ndim != 1 or actions.numel() != probabilities.numel():
		raise ValueError("actions and probabilities must be equal-length vectors")
	pairs = sorted(
		((mirror_action(int(action)), float(probability)) for action, probability in zip(actions, probabilities)),
		key=lambda pair: pair[0],
	)
	return (
		torch.tensor([pair[0] for pair in pairs], dtype=torch.long),
		torch.tensor([pair[1] for pair in pairs], dtype=torch.float32),
	)


def value_weight_for_game(game: ReplayGame, truncation_value_weight: float = 0.05) -> float:
	if not 0.0 <= truncation_value_weight <= 1.0:
		raise ValueError("truncation_value_weight must be between 0 and 1")
	if game.result != 0 or game.result_cause == "repetition":
		return 1.0
	if game.result_cause in _LOW_CONFIDENCE_VALUE_CAUSES:
		return float(truncation_value_weight)
	return 1.0


def _sparse_policy(record: Mapping[str, Any], location: str) -> Tuple[torch.Tensor, torch.Tensor]:
	raw_policy = record.get("pi")
	if not isinstance(raw_policy, Mapping) or not raw_policy:
		raise ValueError(f"{location} must contain a non-empty sparse policy")
	probability_by_action: Dict[int, float] = {}
	for raw_action, raw_probability in raw_policy.items():
		action = int(raw_action)
		if not 0 <= action < C.NUM_SQUARES * C.NUM_SQUARES:
			raise ValueError(f"{location} has an out-of-range action {action}")
		probability = float(raw_probability)
		if not math.isfinite(probability) or probability < 0:
			raise ValueError(f"{location} has an invalid policy probability")
		probability_by_action[action] = probability
	raw_legal = record.get("legal_actions")
	if raw_legal is None:
		legal_actions = sorted(probability_by_action)
	else:
		if not isinstance(raw_legal, (list, tuple)):
			raise ValueError(f"{location} legal_actions must be a list")
		legal_actions = sorted({int(action) for action in raw_legal})
		if any(not 0 <= action < C.NUM_SQUARES * C.NUM_SQUARES for action in legal_actions):
			raise ValueError(f"{location} has an out-of-range legal action")
		if not set(probability_by_action).issubset(legal_actions):
			raise ValueError(f"{location} policy contains an action outside legal support")
	if not legal_actions:
		raise ValueError(f"{location} has empty legal support")
	probabilities = torch.tensor(
		[probability_by_action.get(action, 0.0) for action in legal_actions],
		dtype=torch.float32,
	)
	probability_sum = float(probabilities.sum())
	if not math.isfinite(probability_sum) or probability_sum <= 0:
		raise ValueError(f"{location} policy probabilities must have a positive sum")
	probabilities.div_(probability_sum)
	return torch.tensor(legal_actions, dtype=torch.long), probabilities


def prepare_replay_samples(
	games: Sequence[ReplayGame],
	references: Sequence[ReplaySampleRef],
	expected_channels: int,
	truncation_value_weight: float = 0.05,
) -> List[PreparedReplaySample]:
	"""Convert selected nested replay values to reusable contiguous tensors."""
	prepared: List[PreparedReplaySample] = []
	for reference in references:
		if not 0 <= reference.game_index < len(games):
			raise IndexError(f"game index out of range: {reference.game_index}")
		game = games[reference.game_index]
		if not 0 <= reference.record_index < game.length:
			raise IndexError(f"record index out of range: {reference.record_index}")
		record = game.records[reference.record_index]
		location = f"{game.source_path}:{game.source_line}#{reference.record_index}"
		planes = torch.as_tensor(record.get("planes"), dtype=torch.float32)
		if planes.numel() != expected_channels * C.NUM_SQUARES:
			raise ValueError(f"{location} has an invalid observation shape")
		planes = planes.reshape(expected_channels, C.RANKS, C.FILES).contiguous()
		actions, probabilities = _sparse_policy(record, location)
		value = float(record.get("z"))
		if not math.isfinite(value) or not -1.0 <= value <= 1.0:
			raise ValueError(f"{location} has an invalid value target")
		if reference.mirrored:
			planes = mirror_planes(planes)
			actions, probabilities = mirror_sparse_policy(actions, probabilities)
		prepared.append(
			PreparedReplaySample(
				game_id=game.game_id,
				ply=reference.record_index,
				result_cause=game.result_cause,
				planes=planes,
				actions=actions.contiguous(),
				probabilities=probabilities.contiguous(),
				value=torch.tensor(value, dtype=torch.float32),
				value_weight=torch.tensor(
					value_weight_for_game(game, truncation_value_weight), dtype=torch.float32
				),
				mirrored=reference.mirrored,
			)
		)
	return prepared
