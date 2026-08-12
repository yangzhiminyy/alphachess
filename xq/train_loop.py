from __future__ import annotations

import gc
import hashlib
import json
import os
import platform
import random
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional

from .selfplay import SelfPlayConfig, append_jsonl_game, iter_self_play_games


@dataclass
class TrainLoopConfig:
    games_per_batch: int = 32
    sims_per_move: int = 100
    max_moves: int = 150
    tau_moves: int = 30
    tau_start: float = 1.0
    tau_final: float = 0.25
    selfplay_workers: int = 6
    selfplay_backend: str = "auto"
    inference_batch_size: int = 8
    inference_wait_ms: float = 1.0
    inference_request_timeout_s: float = 30.0
    worker_shutdown_timeout_s: float = 10.0
    train_epochs: int = 1
    train_batch_size: int = 128
    train_lr: float = 3e-4
    train_min_lr: float = 3e-5
    train_weight_decay: float = 1e-4
    train_warmup_steps: int = 500
    train_decay_steps: int = 20_000
    gradient_clip_norm: float = 1.0
    validation_fraction: float = 0.10
    validation_seed: int = 20260812
    allow_legacy_validation: bool = False
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 1e-3
    max_iterations: int = 100
    network_version: str = "v4"
    model_path: str = "models/v4_1/latest.pt"
    data_dir: str = "data/selfplay_v4_1"
    bootstrap_model_path: Optional[str] = "models/v4/latest.pt"
    use_nn: bool = True
    replay_window_files: int = 50
    replay_max_samples: int = 80_000
    replay_max_positions_per_game: int = 64
    decisive_replay_fraction: float = 0.40
    repetition_replay_fraction: float = 0.30
    move_limit_replay_fraction: float = 0.15
    other_draw_replay_fraction: float = 0.15
    move_limit_value_weight: float = 0.05
    mirror_probability: float = 0.50
    arena_games: Optional[int] = None
    arena_sims: int = 100
    arena_interval_batches: int = 4
    arena_workers: int = 6
    arena_seed: int = 20260812
    arena_openings_path: Optional[str] = None
    arena_checkpoints: tuple[int, ...] = (16, 32, 96)
    arena_accept_thresholds: tuple[float, ...] = (0.65, 0.60, 0.55)
    arena_reject_thresholds: tuple[float, ...] = (0.35, 0.40, 0.55)
    arena_confidence_z: float = 1.6448536269514722
    promotion_threshold: float = 0.55
    warmup_generations: int = 0
    generation_dir: str = "models/v4_1/generations"
    arena_history_path: str = "models/v4_1/arena_history.jsonl"
    run_manifest_path: str = "models/v4_1/run_manifest.json"
    rejected_dir: str = "models/v4_1/rejected"
    device: str = "cuda"


@dataclass
class TrainLoopStatus:
    running: bool = False
    iteration: int = 0
    generation: int = 0
    phase: str = "idle"
    games_played: int = 0
    batch_games_completed: int = 0
    batch_games_total: int = 0
    samples_collected: int = 0
    replay_samples: int = 0
    replay_decisive_samples: int = 0
    replay_draw_samples: int = 0
    replay_games: int = 0
    decisive_replay_fraction: float = 0.4
    replay_raw_distribution: Dict[str, int] = field(default_factory=dict)
    replay_sampled_distribution: Dict[str, int] = field(default_factory=dict)
    result_causes: Dict[str, int] = field(default_factory=dict)
    draw_causes: Dict[str, int] = field(default_factory=dict)
    last_train_loss: float = 0.0
    train_metrics: Dict[str, float] = field(default_factory=dict)
    validation_metrics: Dict[str, float] = field(default_factory=dict)
    learner_state: Dict = field(default_factory=dict)
    current_model: str = ""
    candidate_model: str = ""
    candidate_score: Optional[float] = None
    promoted: Optional[bool] = None
    last_arena_result: Dict = field(default_factory=dict)
    arena_decision: Dict = field(default_factory=dict)
    candidate_batches: int = 0
    requested_device: str = "auto"
    active_device: str = ""
    device_name: str = ""
    network_version: str = "v4"
    selfplay_seconds: float = 0.0
    training_seconds: float = 0.0
    arena_seconds: float = 0.0
    positions_per_second: float = 0.0
    effective_selfplay_backend: str = ""
    replay_load_seconds: float = 0.0
    replay_prepare_seconds: float = 0.0
    evaluator_metrics: Dict[str, float] = field(default_factory=dict)
    error: str = ""
    message: str = ""

    def to_dict(self) -> Dict:
        return {
            "running": self.running,
            "iteration": self.iteration,
            "generation": self.generation,
            "phase": self.phase,
            "games_played": self.games_played,
            "batch_games_completed": self.batch_games_completed,
            "batch_games_total": self.batch_games_total,
            "samples_collected": self.samples_collected,
            "replay_samples": self.replay_samples,
            "replay_decisive_samples": self.replay_decisive_samples,
            "replay_draw_samples": self.replay_draw_samples,
            "replay_games": self.replay_games,
            "decisive_replay_fraction": self.decisive_replay_fraction,
            "replay_raw_distribution": dict(self.replay_raw_distribution),
            "replay_sampled_distribution": dict(self.replay_sampled_distribution),
            "result_causes": dict(self.result_causes),
            "draw_causes": dict(self.draw_causes),
            "last_train_loss": self.last_train_loss,
            "train_metrics": dict(self.train_metrics),
            "validation_metrics": dict(self.validation_metrics),
            "learner_state": dict(self.learner_state),
            "current_model": self.current_model,
            "candidate_model": self.candidate_model,
            "candidate_score": self.candidate_score,
            "promoted": self.promoted,
            "last_arena_result": dict(self.last_arena_result),
            "arena_decision": dict(self.arena_decision),
            "candidate_batches": self.candidate_batches,
            "requested_device": self.requested_device,
            "active_device": self.active_device,
            "device_name": self.device_name,
            "network_version": self.network_version,
            "selfplay_seconds": self.selfplay_seconds,
            "training_seconds": self.training_seconds,
            "arena_seconds": self.arena_seconds,
            "positions_per_second": self.positions_per_second,
            "effective_selfplay_backend": self.effective_selfplay_backend,
            "replay_load_seconds": self.replay_load_seconds,
            "replay_prepare_seconds": self.replay_prepare_seconds,
            "evaluator_metrics": dict(self.evaluator_metrics),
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


def _replay_version(game: Dict) -> str:
    # Historical replay files predate explicit metadata and are legacy data.
    return str(game.get("network_version") or "legacy").lower()


def observation_channels(network_version: Optional[str]) -> int:
    version = (network_version or "legacy").lower()
    if version == "v4":
        return 20
    if version == "v3":
        return 18
    if version == "legacy":
        return 15
    raise ValueError(f"unsupported network version: {network_version}")


def resolve_arena_games(network_version: str, configured_games: Optional[int]) -> int:
    """Keep the historical four-game gate outside fresh v4 defaults."""
    if configured_games is None:
        return 96 if network_version.strip().lower() == "v4" else 4
    games = int(configured_games)
    if games < 0:
        raise ValueError("arena_games must be non-negative")
    return games


def validate_train_loop_config(config: TrainLoopConfig) -> None:
    """Reject ambiguous or unsafe training configurations before touching disk."""
    if config.games_per_batch <= 0:
        raise ValueError("games_per_batch must be positive")
    if config.sims_per_move < 0:
        raise ValueError("sims_per_move must be non-negative")
    if config.max_moves <= 0:
        raise ValueError("max_moves must be positive")
    if config.selfplay_workers <= 0:
        raise ValueError("selfplay_workers must be positive")
    if config.selfplay_backend not in {"auto", "thread", "process"}:
        raise ValueError("selfplay_backend must be 'auto', 'thread', or 'process'")
    if config.inference_batch_size <= 0:
        raise ValueError("inference_batch_size must be positive")
    if config.inference_wait_ms < 0:
        raise ValueError("inference_wait_ms must be non-negative")
    if config.inference_request_timeout_s <= 0 or config.worker_shutdown_timeout_s <= 0:
        raise ValueError("process timeouts must be positive")
    if config.train_epochs <= 0 or config.train_batch_size <= 0:
        raise ValueError("training epochs and batch size must be positive")
    if config.train_lr <= 0 or config.train_min_lr < 0:
        raise ValueError("learning rates must be non-negative and base lr must be positive")
    if config.train_min_lr > config.train_lr:
        raise ValueError("train_min_lr cannot exceed train_lr")
    if config.train_warmup_steps < 0 or config.train_decay_steps <= 0:
        raise ValueError("scheduler steps are invalid")
    if config.gradient_clip_norm <= 0:
        raise ValueError("gradient_clip_norm must be positive")
    if not 0.0 <= config.validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in [0, 1)")
    if config.early_stopping_patience <= 0 or config.early_stopping_min_delta < 0:
        raise ValueError("early stopping configuration is invalid")
    if config.replay_window_files <= 0 or config.replay_max_samples <= 0:
        raise ValueError("replay limits must be positive")
    if config.replay_max_positions_per_game <= 0:
        raise ValueError("replay_max_positions_per_game must be positive")
    replay_fractions = (
        config.decisive_replay_fraction,
        config.repetition_replay_fraction,
        config.move_limit_replay_fraction,
        config.other_draw_replay_fraction,
    )
    if any(value < 0.0 or value > 1.0 for value in replay_fractions):
        raise ValueError("replay stratum fractions must be between 0 and 1")
    if sum(replay_fractions) <= 0.0:
        raise ValueError("at least one replay stratum fraction must be positive")
    if not 0.0 <= config.move_limit_value_weight <= 1.0:
        raise ValueError("move_limit_value_weight must be between 0 and 1")
    if not 0.0 <= config.mirror_probability <= 1.0:
        raise ValueError("mirror_probability must be between 0 and 1")
    if config.arena_interval_batches <= 0 or config.arena_workers <= 0:
        raise ValueError("Arena interval and workers must be positive")
    if not config.arena_checkpoints:
        raise ValueError("arena_checkpoints cannot be empty")
    if tuple(sorted(set(config.arena_checkpoints))) != tuple(config.arena_checkpoints):
        raise ValueError("arena_checkpoints must be unique and increasing")
    if any(value <= 0 or value % 2 for value in config.arena_checkpoints):
        raise ValueError("arena_checkpoints must contain positive even game counts")
    if not (
        len(config.arena_checkpoints)
        == len(config.arena_accept_thresholds)
        == len(config.arena_reject_thresholds)
    ):
        raise ValueError("Arena checkpoint and threshold schedules must have equal lengths")
    for accept, reject in zip(config.arena_accept_thresholds, config.arena_reject_thresholds):
        if not 0.0 <= reject <= accept <= 1.0:
            raise ValueError("Arena thresholds must satisfy 0 <= reject <= accept <= 1")
    if config.arena_confidence_z <= 0:
        raise ValueError("arena_confidence_z must be positive")
    if not 0.0 <= config.promotion_threshold <= 1.0:
        raise ValueError("promotion_threshold must be between 0 and 1")
    if config.arena_games is not None and int(config.arena_games) < 0:
        raise ValueError("arena_games must be non-negative")
    for name, path in (
        ("model_path", config.model_path),
        ("data_dir", config.data_dir),
        ("generation_dir", config.generation_dir),
        ("arena_history_path", config.arena_history_path),
        ("run_manifest_path", config.run_manifest_path),
        ("rejected_dir", config.rejected_dir),
    ):
        if not str(path).strip():
            raise ValueError(f"{name} cannot be empty")
    if config.network_version.strip().lower() == "v4":
        if not config.generation_dir.strip() or not config.arena_history_path.strip():
            raise ValueError("generation_dir and arena_history_path are required for v4")
        if os.path.abspath(config.model_path) == os.path.abspath(config.bootstrap_model_path or ""):
            raise ValueError("model_path and bootstrap_model_path must be different")


def load_replay_records(
    data_dir: str,
    max_files: int,
    max_samples: int,
    expected_network_version: Optional[str] = None,
) -> List[Dict]:
    """Load the newest compatible replay records, preserving chronological order."""
    if max_files <= 0 or max_samples <= 0 or not os.path.isdir(data_dir):
        return []
    expected = expected_network_version.lower() if expected_network_version else None
    expected_channels = observation_channels(expected)
    paths = [
        os.path.join(data_dir, name)
        for name in os.listdir(data_dir)
        if name.endswith(".jsonl") and os.path.isfile(os.path.join(data_dir, name))
    ]
    paths.sort(key=lambda path: (os.path.getmtime(path), path))
    records: List[Dict] = []
    for path in paths[-max_files:]:
        with open(path, "r", encoding="utf-8") as replay_file:
            for line_number, line in enumerate(replay_file, 1):
                if not line.strip():
                    continue
                try:
                    game = json.loads(line)
                except json.JSONDecodeError as exc:
                    if not line.endswith("\n"):
                        # A crash can interrupt only the final append; retain all
                        # previously flushed games and ignore that incomplete tail.
                        continue
                    raise ValueError(f"invalid replay JSON in {path}:{line_number}") from exc
                actual = _replay_version(game)
                if expected and actual != expected:
                    raise ValueError(
                        f"incompatible replay {path}:{line_number}: network version is "
                        f"{actual}, expected {expected}"
                    )
                game_records = game.get("records", [])
                if expected:
                    for record_index, record in enumerate(game_records):
                        planes = record.get("planes")
                        if not isinstance(planes, list) or len(planes) != expected_channels:
                            raise ValueError(
                                f"incompatible replay record {path}:{line_number}#{record_index}: "
                                f"expected {expected_channels} observation planes"
                            )
                records.extend(game_records)
    return records[-max_samples:]


def balanced_replay_indices(
    records: List[Dict],
    decisive_fraction: float,
    seed: int,
    num_samples: Optional[int] = None,
) -> List[int]:
    """Return deterministic exact outcome quotas, with replacement as needed."""
    if not 0.0 <= decisive_fraction <= 1.0:
        raise ValueError("decisive_replay_fraction must be between 0 and 1")
    total = len(records) if num_samples is None else int(num_samples)
    if total <= 0 or not records:
        return []
    decisive = [index for index, record in enumerate(records) if float(record.get("z", 0.0)) != 0.0]
    draws = [index for index, record in enumerate(records) if float(record.get("z", 0.0)) == 0.0]
    rng = random.Random(seed)
    if not decisive:
        selected = rng.choices(draws, k=total)
    elif not draws:
        selected = rng.choices(decisive, k=total)
    else:
        decisive_count = round(total * decisive_fraction)
        selected = rng.choices(decisive, k=decisive_count)
        selected.extend(rng.choices(draws, k=total - decisive_count))
    rng.shuffle(selected)
    return selected


def should_promote(
    candidate_score: Optional[float],
    threshold: float,
    champion_exists: bool,
    arena_games: int,
) -> bool:
    if not champion_exists or arena_games <= 0:
        return True
    return candidate_score is not None and candidate_score >= threshold


def apply_promotion_decision(
    candidate_path: str,
    champion_path: str,
    promote: bool,
    snapshot_path: Optional[str] = None,
) -> None:
    """Atomically promote a candidate, or leave both checkpoints untouched."""
    if promote:
        if snapshot_path:
            if os.path.exists(snapshot_path):
                raise FileExistsError(f"generation snapshot already exists: {snapshot_path}")
            os.makedirs(os.path.dirname(snapshot_path) or ".", exist_ok=True)
            shutil.copy2(candidate_path, snapshot_path)
        os.replace(candidate_path, champion_path)


def generation_snapshot_path(generation_dir: str, generation: int) -> str:
    return os.path.join(generation_dir, f"generation_{generation:04d}.pt")


def append_arena_history(path: str, record: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    append_jsonl_game(path, record)


def file_sha256(path: str) -> Optional[str]:
    if not path or not os.path.isfile(path):
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_json(path: str, payload: Dict) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = f"{path}.tmp.{os.getpid()}.{uuid.uuid4().hex}"
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as output:
            json.dump(payload, output, ensure_ascii=False, indent=2, sort_keys=True)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.remove(temporary)


def write_run_manifest(config: TrainLoopConfig) -> Dict:
    """Append one auditable run identity without mutating model or replay data."""
    try:
        git_commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip()
        git_dirty = bool(subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            capture_output=True,
            text=True,
            timeout=3,
            check=True,
        ).stdout.strip())
    except Exception:
        git_commit = None
        git_dirty = None
    try:
        import torch

        runtime = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
        }
    except Exception as exc:
        runtime = {"python": sys.version.split()[0], "torch_error": str(exc)}
    run = {
        "run_id": f"{time.strftime('%Y%m%dT%H%M%S')}-{uuid.uuid4().hex[:8]}",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "bootstrap_sha256": file_sha256(config.bootstrap_model_path or ""),
        "champion_sha256": file_sha256(config.model_path),
        "runtime": runtime,
        "config": asdict(config),
    }
    manifest: Dict = {"schema_version": 1, "runs": []}
    if os.path.exists(config.run_manifest_path):
        try:
            with open(config.run_manifest_path, encoding="utf-8") as source:
                existing = json.load(source)
            if isinstance(existing, dict) and isinstance(existing.get("runs"), list):
                manifest = existing
        except (OSError, json.JSONDecodeError):
            # Preserve the unreadable file for diagnosis rather than replacing it.
            raise ValueError(f"invalid run manifest: {config.run_manifest_path}")
    manifest["runs"].append(run)
    _atomic_json(config.run_manifest_path, manifest)
    return run


def _notify(message: str, status_callback: Optional[Callable[[str], None]]) -> None:
    _global_status.message = message
    if status_callback:
        status_callback(message)


def _stop(status_callback: Optional[Callable[[str], None]]) -> bool:
    _global_status.phase = "stopped"
    _global_status.running = False
    _notify("训练已停止", status_callback)
    return False


def _release_cuda(device) -> None:
    gc.collect()
    if device.type == "cuda":
        import torch

        torch.cuda.empty_cache()


def _stable_seed(*parts: object) -> int:
    payload = "\0".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def _archive_candidate(
    candidate_path: str,
    rejected_dir: str,
    reason: str,
    evidence: Optional[Dict] = None,
) -> Optional[str]:
    """Move one exact candidate to a unique, recoverable archive path."""
    if not os.path.isfile(candidate_path):
        return None
    os.makedirs(rejected_dir, exist_ok=True)
    digest = file_sha256(candidate_path) or "unknown"
    safe_reason = "".join(character if character.isalnum() else "-" for character in reason)
    safe_reason = safe_reason.strip("-") or "archived"
    timestamp = time.strftime("%Y%m%dT%H%M%S")
    extension = os.path.splitext(candidate_path)[1] or ".pt"
    archive_path = os.path.join(
        rejected_dir,
        f"candidate-{timestamp}-{safe_reason}-{digest[:12]}-{uuid.uuid4().hex[:8]}{extension}",
    )
    os.replace(candidate_path, archive_path)
    _atomic_json(
        f"{archive_path}.json",
        {
            "archived_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "reason": reason,
            "source_path": os.path.normpath(candidate_path),
            "archive_path": os.path.normpath(archive_path),
            "sha256": digest,
            "evidence": dict(evidence or {}),
        },
    )
    return archive_path


def _load_opening_suite(path: Optional[str]):
    if not path:
        return None
    from scripts.arena import Opening, OpeningSuite, validate_opening_suite

    with open(path, encoding="utf-8") as source:
        payload = json.load(source)
    if not isinstance(payload, dict) or not isinstance(payload.get("openings"), list):
        raise ValueError("Arena opening file must contain an openings list")
    suite = OpeningSuite(
        version=str(payload.get("version") or os.path.basename(path)),
        openings=tuple(
            Opening(
                str(opening.get("id") or opening.get("opening_id") or f"opening-{index:03d}"),
                tuple(tuple(move) for move in opening.get("moves", ())),
            )
            for index, opening in enumerate(payload["openings"], start=1)
        ),
    )
    validate_opening_suite(suite)
    return suite


def _validation_game_fingerprint(games) -> str:
    payload = "\n".join(sorted(str(game.game_id) for game in games))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _arena_progress_path(config: TrainLoopConfig, candidate_id: str) -> str:
    return os.path.join(config.rejected_dir, "arena_progress", f"{candidate_id}.json")


def _arena_progress_callback(
    config: TrainLoopConfig,
    candidate_id: str,
    candidate_generation: int,
    candidate_sha256: Optional[str],
    champion_generation: int,
    champion_sha256: Optional[str],
):
    path = _arena_progress_path(config, candidate_id)

    def persist(snapshot: Dict) -> None:
        payload = {
            "schema_version": 1,
            "completed": False,
            "updated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "candidate_id": candidate_id,
            "candidate_generation": candidate_generation,
            "candidate_sha256": candidate_sha256,
            "champion_generation": champion_generation,
            "champion_sha256": champion_sha256,
            "snapshot": snapshot,
        }
        _atomic_json(path, payload)
        _global_status.arena_decision = dict(snapshot.get("gate") or {})

    return path, persist


def _combine_epoch_metrics(epoch_metrics: List[Dict[str, float]]) -> Dict[str, float]:
    if not epoch_metrics:
        return {}
    samples = sum(int(metrics.get("samples", 0)) for metrics in epoch_metrics)
    combined: Dict[str, float] = {
        "samples": samples,
        "epochs": len(epoch_metrics),
        "optimizer_steps": sum(int(metrics.get("optimizer_steps", 0)) for metrics in epoch_metrics),
        "clipped_steps": sum(int(metrics.get("clipped_steps", 0)) for metrics in epoch_metrics),
        "gradient_norm_max": max(float(metrics.get("gradient_norm_max", 0.0)) for metrics in epoch_metrics),
    }
    for key in (
        "total_loss",
        "policy_loss",
        "value_loss",
        "policy_kl",
        "value_sign_accuracy",
        "gradient_norm_mean",
    ):
        combined[key] = sum(
            float(metrics.get(key, 0.0)) * int(metrics.get("samples", 0))
            for metrics in epoch_metrics
        ) / max(1, samples)
    combined["global_step"] = int(epoch_metrics[-1].get("global_step", 0))
    combined["learning_rate"] = float(epoch_metrics[-1].get("learning_rate", 0.0))
    return combined


def _finish_iteration() -> bool:
    _global_status.current_model = _global_status.current_model or ""
    _global_status.iteration += 1
    _global_status.phase = "iteration_complete"
    return True


def _run_learning_and_gate(
    config: TrainLoopConfig,
    version: str,
    device,
    champion_exists: bool,
    champion_generation: int,
    configured_arena_games: int,
    status_callback: Optional[Callable[[str], None]],
) -> bool:
    """Prepare replay once, update a persistent candidate, and gate it when due."""
    global _stop_requested

    import torch
    from statistics import NormalDist
    from torch.utils.data import DataLoader

    from .learner import (
        EarlyStoppingState,
        LearnerConfig,
        PreparedReplayDataset,
        build_optimizer_and_scheduler,
        collate_sparse_samples,
        evaluate_model,
        restore_learner_state,
        snapshot_learner_state,
        train_epoch,
        update_early_stopping,
    )
    from .model_io import create_model, load_checkpoint, save_checkpoint
    from .replay import (
        load_replay_games,
        prepare_replay_samples,
        replay_distribution,
        sample_game_stratified,
        select_complete_game_window,
        split_replay_games,
    )

    replay_started = time.perf_counter()
    replay_games = load_replay_games(
        config.data_dir,
        max_files=config.replay_window_files,
        expected_network_version=version,
    )
    replay_games = select_complete_game_window(replay_games, config.replay_max_samples)
    _global_status.replay_load_seconds = time.perf_counter() - replay_started
    _global_status.replay_games = len(replay_games)
    _global_status.replay_samples = sum(game.length for game in replay_games)
    _global_status.replay_decisive_samples = sum(
        1
        for game in replay_games
        for record in game.records
        if float(record.get("z", 0.0)) != 0.0
    )
    _global_status.replay_draw_samples = (
        _global_status.replay_samples - _global_status.replay_decisive_samples
    )
    _global_status.decisive_replay_fraction = config.decisive_replay_fraction
    raw_games, raw_positions = replay_distribution(replay_games)
    _global_status.replay_raw_distribution = {
        "games": raw_games,
        "positions": raw_positions,
    }
    if not replay_games or _global_status.replay_samples <= 0:
        raise RuntimeError("self-play completed but the replay window contains no complete samples")

    training_games, validation_games = split_replay_games(
        replay_games,
        validation_fraction=config.validation_fraction,
        validation_seed=config.validation_seed,
        allow_legacy_validation=config.allow_legacy_validation,
    )
    if not training_games:
        _global_status.train_metrics = {
            "status": "waiting_for_training_games",
            "samples": 0,
        }
        _global_status.validation_metrics = {
            "status": "reserved",
            "games": len(validation_games),
        }
        _global_status.phase = "waiting_for_replay"
        _global_status.current_model = config.model_path
        _notify(
            "Replay currently contains only validation games; collecting another self-play batch.",
            status_callback,
        )
        return _finish_iteration()

    fractions = {
        "decisive": config.decisive_replay_fraction,
        "repetition_draw": config.repetition_replay_fraction,
        "move_limit_draw": config.move_limit_replay_fraction,
        "other_draw": config.other_draw_replay_fraction,
    }
    run_id = str(_global_status.learner_state.get("run_id", "direct"))
    champion_identity = file_sha256(config.model_path) if champion_exists else None
    source_identity = champion_identity or f"no-champion:{version}"
    sample_seed = _stable_seed(
        run_id,
        source_identity,
        _global_status.iteration,
        "replay",
    )
    training_selection = sample_game_stratified(
        training_games,
        total_samples=config.replay_max_samples,
        max_positions_per_game=config.replay_max_positions_per_game,
        stratum_fractions=fractions,
        seed=sample_seed,
        mirror_probability=config.mirror_probability,
    )
    validation_capacity = sum(
        min(game.length, config.replay_max_positions_per_game)
        for game in validation_games
    )
    validation_selection = sample_game_stratified(
        validation_games,
        total_samples=validation_capacity,
        max_positions_per_game=config.replay_max_positions_per_game,
        stratum_fractions=fractions,
        seed=config.validation_seed,
        mirror_probability=0.0,
    )
    _global_status.replay_sampled_distribution = {
        "games": dict(training_selection.sampled_game_counts),
        "positions": dict(training_selection.sampled_position_counts),
    }
    if not training_selection.samples:
        raise RuntimeError("replay sampling produced no training positions")

    prepare_started = time.perf_counter()
    expected_channels = observation_channels(version)
    training_samples = prepare_replay_samples(
        training_games,
        training_selection.samples,
        expected_channels=expected_channels,
        truncation_value_weight=config.move_limit_value_weight,
    )
    validation_samples = prepare_replay_samples(
        validation_games,
        validation_selection.samples,
        expected_channels=expected_channels,
        truncation_value_weight=config.move_limit_value_weight,
    )
    _global_status.replay_prepare_seconds = time.perf_counter() - prepare_started

    train_generator = torch.Generator()
    train_generator.manual_seed(sample_seed % (2**63 - 1))
    train_loader = DataLoader(
        PreparedReplayDataset(training_samples),
        batch_size=config.train_batch_size,
        shuffle=True,
        generator=train_generator,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_sparse_samples,
    )
    validation_loader = None
    if validation_samples:
        validation_loader = DataLoader(
            PreparedReplayDataset(validation_samples),
            batch_size=config.train_batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=(device.type == "cuda"),
            collate_fn=collate_sparse_samples,
        )

    learner_config = LearnerConfig(
        learning_rate=config.train_lr,
        weight_decay=config.train_weight_decay,
        warmup_steps=config.train_warmup_steps,
        cosine_decay_steps=config.train_decay_steps,
        minimum_learning_rate=config.train_min_lr,
        gradient_clip_norm=config.gradient_clip_norm,
    )
    candidate_path = _candidate_path(config.model_path)
    candidate_generation = champion_generation + 1
    candidate_id = uuid.uuid4().hex
    candidate_batches = 0
    global_step = 0
    early_state = EarlyStoppingState()
    validation_fingerprint = _validation_game_fingerprint(validation_games)
    resume_reason = "fresh_candidate"
    stale_archive = None
    model = optimizer = scheduler = None

    if os.path.isfile(candidate_path):
        try:
            candidate = load_checkpoint(
                candidate_path,
                device,
                expected_network_version=version,
            )
            if candidate.generation != candidate_generation:
                raise ValueError(
                    f"candidate generation {candidate.generation} does not follow champion "
                    f"generation {champion_generation}"
                )
            model = candidate.model
            optimizer, scheduler = build_optimizer_and_scheduler(model, learner_config)
            resume = restore_learner_state(
                optimizer,
                scheduler,
                learner_config,
                candidate.optimizer_state_dict,
                candidate.scheduler_state_dict,
                candidate.trainer_state,
                expected_source_champion_identity=source_identity,
            )
            if not resume.restored:
                raise ValueError(resume.reason)
            global_step = resume.global_step
            candidate_batches = int(candidate.trainer_state.get("candidate_batches", 0))
            candidate_id = str(candidate.trainer_state.get("candidate_id") or candidate_id)
            saved_fingerprint = str(
                candidate.trainer_state.get("validation_game_fingerprint") or ""
            )
            saved_early = dict(candidate.trainer_state.get("early_stopping") or {})
            if saved_fingerprint == validation_fingerprint and saved_early:
                saved_best = saved_early.get("best_validation_loss")
                early_state = EarlyStoppingState(
                    best_validation_loss=(
                        float(saved_best) if saved_best is not None else float("inf")
                    ),
                    bad_epochs=int(saved_early.get("bad_epochs", 0)),
                )
            resume_reason = resume.reason
        except Exception as exc:
            model = optimizer = scheduler = None
            _release_cuda(device)
            stale_archive = _archive_candidate(
                candidate_path,
                config.rejected_dir,
                "stale-candidate",
                {
                    "error": str(exc),
                    "expected_generation": candidate_generation,
                    "source_champion_identity": source_identity,
                },
            )
            resume_reason = f"stale_candidate_archived: {exc}"

    if model is None:
        if champion_exists:
            model = load_checkpoint(
                config.model_path,
                device,
                expected_network_version=version,
            ).model
        else:
            model = create_model(version).to(device)
        optimizer, scheduler = build_optimizer_and_scheduler(model, learner_config)

    assert optimizer is not None and scheduler is not None
    _global_status.phase = "training"
    _notify(
        f"Training candidate generation {candidate_generation}: "
        f"{len(training_samples)} train / {len(validation_samples)} validation samples.",
        status_callback,
    )
    training_started = time.perf_counter()
    early_stop_recommended = False
    epoch_metrics: List[Dict[str, float]] = []
    completed_optimizer_steps = 0
    try:
        for _epoch in range(config.train_epochs):
            if _stop_requested:
                break
            metrics = train_epoch(
                model,
                train_loader,
                device,
                optimizer,
                scheduler,
                global_step,
                gradient_clip_norm=config.gradient_clip_norm,
            )
            global_step = int(metrics["global_step"])
            completed_optimizer_steps += int(metrics.get("optimizer_steps", 0))
            epoch_metrics.append(metrics)

        train_metrics = _combine_epoch_metrics(epoch_metrics)
        if validation_loader is not None and not _stop_requested:
            validation_metrics = evaluate_model(model, validation_loader, device)
            early_state, early_stop_recommended = update_early_stopping(
                early_state,
                float(validation_metrics["total_loss"]),
                patience=config.early_stopping_patience,
                minimum_delta=config.early_stopping_min_delta,
            )
            validation_metrics["status"] = "ready"
        else:
            validation_metrics = {
                "status": "pending" if validation_loader is None else "skipped_on_stop",
                "samples": len(validation_samples),
            }
        if completed_optimizer_steps > 0:
            candidate_batches += 1

        learner_snapshot = snapshot_learner_state(
            optimizer,
            scheduler,
            global_step,
            learner_config,
            source_identity,
        )
        learner_snapshot["trainer_state"].update(
            {
                "candidate_id": candidate_id,
                "candidate_batches": candidate_batches,
                "parent_generation": champion_generation,
                "validation_game_fingerprint": validation_fingerprint,
                "early_stopping": {
                    "best_validation_loss": (
                        None
                        if early_state.best_validation_loss == float("inf")
                        else early_state.best_validation_loss
                    ),
                    "bad_epochs": early_state.bad_epochs,
                    "recommended": early_stop_recommended,
                },
                "arena_state": {
                    "decision": "pending",
                    "next_batch": config.arena_interval_batches,
                },
                "last_iteration": _global_status.iteration,
                "run_id": run_id,
            }
        )
        os.makedirs(os.path.dirname(candidate_path) or ".", exist_ok=True)
        save_checkpoint(
            candidate_path,
            model,
            version,
            generation=candidate_generation,
            training_metadata={
                "iteration": _global_status.iteration,
                "candidate_id": candidate_id,
                "candidate_batches": candidate_batches,
                "parent_generation": champion_generation,
                "parent_sha256": champion_identity,
                "replay_games": len(replay_games),
                "train_samples": len(training_samples),
                "validation_samples": len(validation_samples),
                "train_metrics": train_metrics,
                "validation_metrics": validation_metrics,
                "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            },
            optimizer_state_dict=learner_snapshot["optimizer_state_dict"],
            scheduler_state_dict=learner_snapshot["scheduler_state_dict"],
            trainer_state=learner_snapshot["trainer_state"],
        )
        _global_status.train_metrics = train_metrics
        _global_status.validation_metrics = validation_metrics
        _global_status.last_train_loss = float(train_metrics.get("total_loss", 0.0))
        _global_status.candidate_model = candidate_path
        _global_status.candidate_batches = candidate_batches
        prior_run_fields = {
            key: value
            for key, value in _global_status.learner_state.items()
            if key in ("run_id", "manifest_path")
        }
        _global_status.learner_state = {
            **prior_run_fields,
            "candidate_id": candidate_id,
            "candidate_batches": candidate_batches,
            "global_step": global_step,
            "resume_reason": resume_reason,
            "stale_archive": stale_archive,
            "early_stopping": dict(learner_snapshot["trainer_state"]["early_stopping"]),
            "train_games": len(training_games),
            "validation_games": len(validation_games),
        }
    finally:
        _global_status.training_seconds = time.perf_counter() - training_started
        del model, optimizer, scheduler, train_loader, validation_loader
        _release_cuda(device)

    if _stop_requested:
        return _stop(status_callback)

    warmup_promotion = (
        champion_exists
        and candidate_generation <= max(0, config.warmup_generations)
    )
    gate_due = (
        version != "v4"
        or candidate_batches >= config.arena_interval_batches
        or early_stop_recommended
    )
    if champion_exists and configured_arena_games > 0 and not warmup_promotion and not gate_due:
        _global_status.promoted = None
        _global_status.candidate_score = None
        _global_status.arena_decision = {
            "decision": "pending",
            "reason": "arena_interval",
            "candidate_id": candidate_id,
            "candidate_batches": candidate_batches,
            "required_batches": config.arena_interval_batches,
        }
        _global_status.current_model = config.model_path
        _notify(
            f"Candidate saved ({candidate_batches}/{config.arena_interval_batches} batches); "
            "Arena deferred.",
            status_callback,
        )
        return _finish_iteration()

    candidate_hash = file_sha256(candidate_path)
    candidate_score: Optional[float] = None
    arena_result: Optional[Dict] = None
    arena_decision: Dict = {}
    effective_arena_games = 0 if warmup_promotion else configured_arena_games
    arena_started = time.perf_counter()
    if not champion_exists:
        arena_decision = {"decision": "promote", "reason": "initial_champion"}
    elif effective_arena_games <= 0:
        arena_decision = {"decision": "promote", "reason": "arena_disabled"}
    elif warmup_promotion:
        arena_decision = {"decision": "promote", "reason": "warmup_generation"}
    else:
        _global_status.phase = "arena"
        requested_games = (
            effective_arena_games
            if effective_arena_games % 2 == 0
            else effective_arena_games + 1
        )
        _notify(
            f"Evaluating candidate generation {candidate_generation} "
            f"with up to {requested_games} paired Arena games.",
            status_callback,
        )
        from scripts.arena import GateCheckpoint, arena, sequential_arena

        opening_suite = _load_opening_suite(config.arena_openings_path)
        shared_params = {
            "sims": config.arena_sims,
            "strict_model": True,
            "device": str(device),
            "inference_batch_size": config.inference_batch_size,
            "inference_wait_ms": config.inference_wait_ms,
        }
        eligible = [
            (games, accept, reject)
            for games, accept, reject in zip(
                config.arena_checkpoints,
                config.arena_accept_thresholds,
                config.arena_reject_thresholds,
            )
            if games <= requested_games
        ]
        try:
            if not eligible:
                arena_result = arena(
                    engine_a="mcts_nn",
                    engine_b="mcts_nn",
                    model_a=candidate_path,
                    model_b=config.model_path,
                    params_a=shared_params,
                    params_b=shared_params,
                    n_games=requested_games,
                    verbose=False,
                    workers=config.arena_workers,
                    opening_suite=opening_suite,
                    seed=config.arena_seed + (candidate_generation * 10_000),
                    max_moves=config.max_moves,
                    strict=True,
                    should_stop=lambda: _stop_requested,
                )
                candidate_score = float(arena_result["win_rate"])
                promoted = candidate_score >= config.promotion_threshold
                arena_decision = {
                    "decision": "promote" if promoted else "reject",
                    "reason": "compatibility_threshold",
                    "games": int(arena_result["n_games"]),
                    "score": candidate_score,
                    "threshold": config.promotion_threshold,
                }
            else:
                maximum_configured = max(config.arena_checkpoints)
                schedule = [
                    GateCheckpoint(
                        games=int(games),
                        accept_score=float(accept),
                        reject_score=float(reject),
                        minimum_lower_bound=(0.50 if games == maximum_configured else None),
                    )
                    for games, accept, reject in eligible
                ]
                if schedule[-1].games < requested_games:
                    schedule.append(
                        GateCheckpoint(
                            games=requested_games,
                            accept_score=config.promotion_threshold,
                            reject_score=config.promotion_threshold,
                            minimum_lower_bound=0.50,
                        )
                    )
                confidence_level = NormalDist().cdf(config.arena_confidence_z)
                arena_progress_path, checkpoint_callback = _arena_progress_callback(
                    config,
                    candidate_id,
                    candidate_generation,
                    candidate_hash,
                    champion_generation,
                    champion_identity,
                )
                _global_status.learner_state["arena_progress_path"] = arena_progress_path
                arena_result = sequential_arena(
                    engine_a="mcts_nn",
                    engine_b="mcts_nn",
                    model_a=candidate_path,
                    model_b=config.model_path,
                    params_a=shared_params,
                    params_b=shared_params,
                    schedule=tuple(schedule),
                    confidence_level=confidence_level,
                    verbose=False,
                    workers=config.arena_workers,
                    opening_suite=opening_suite,
                    seed=config.arena_seed + (candidate_generation * 10_000),
                    max_moves=config.max_moves,
                    strict=True,
                    should_stop=lambda: _stop_requested,
                    checkpoint_callback=checkpoint_callback,
                )
                candidate_score = float(arena_result["win_rate"])
                arena_decision = dict(arena_result["gate"])
                arena_decision["decision"] = str(arena_result["decision"])
        except Exception:
            if _stop_requested:
                _global_status.arena_seconds = time.perf_counter() - arena_started
                _global_status.arena_decision = {
                    "decision": "interrupted",
                    "reason": "stop_requested",
                    "candidate_id": candidate_id,
                }
                return _stop(status_callback)
            raise

    _global_status.arena_seconds = time.perf_counter() - arena_started
    promoted = arena_decision.get("decision") == "promote"
    rejected = arena_decision.get("decision") == "reject"
    if not promoted and not rejected:
        raise RuntimeError(f"Arena returned no final decision: {arena_decision}")

    snapshot_path = None
    archive_path = None
    _global_status.phase = "promotion"
    if promoted:
        if version == "v4":
            snapshot_path = generation_snapshot_path(
                config.generation_dir,
                candidate_generation,
            )
        # Promotion is a single rename on one volume.  Store the same candidate
        # bytes in the immutable generation snapshot so model identity remains
        # auditable without a copy-then-replace interruption window.
        if snapshot_path:
            if os.path.exists(snapshot_path):
                raise FileExistsError(
                    f"generation snapshot already exists: {snapshot_path}"
                )
            os.makedirs(os.path.dirname(snapshot_path) or ".", exist_ok=True)
            try:
                os.link(candidate_path, snapshot_path)
            except OSError:
                shutil.copy2(candidate_path, snapshot_path)
        apply_promotion_decision(
            candidate_path,
            config.model_path,
            True,
            snapshot_path=None,
        )
        _global_status.generation = candidate_generation
        _notify(
            f"Candidate generation {candidate_generation} promoted; "
            f"score={candidate_score}, loss={_global_status.last_train_loss:.4f}.",
            status_callback,
        )
    else:
        archive_path = _archive_candidate(
            candidate_path,
            config.rejected_dir,
            "arena-rejected",
            {
                "candidate_id": candidate_id,
                "candidate_generation": candidate_generation,
                "candidate_sha256": candidate_hash,
                "champion_sha256": champion_identity,
                "arena_decision": arena_decision,
            },
        )
        _global_status.candidate_model = archive_path or ""
        _global_status.learner_state["rejected_archive"] = archive_path
        _notify(
            f"Candidate generation {candidate_generation} rejected; champion unchanged; "
            f"score={candidate_score}.",
            status_callback,
        )

    _global_status.promoted = promoted
    _global_status.candidate_score = candidate_score
    _global_status.arena_decision = dict(arena_decision)
    if arena_result is not None:
        history_record = {
            "schema_version": 2,
            "decision_id": uuid.uuid4().hex,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "iteration": _global_status.iteration,
            "candidate_id": candidate_id,
            "champion_generation": champion_generation,
            "candidate_generation": candidate_generation,
            "candidate_model": candidate_path,
            "champion_model": config.model_path,
            "candidate_sha256": candidate_hash,
            "champion_sha256": champion_identity,
            "generation_snapshot": snapshot_path,
            "rejected_archive": archive_path,
            "games": int(arena_result["n_games"]),
            "wins": int(arena_result["wins"]),
            "draws": int(arena_result["draws"]),
            "losses": int(arena_result["losses"]),
            "score": candidate_score,
            "promotion_threshold": config.promotion_threshold,
            "promoted": promoted,
            "decision": arena_decision,
            "opening_suite_version": arena_result.get("opening_suite_version"),
            "opening_suite_hash": arena_result.get("opening_suite_hash"),
            "game_records": list(arena_result.get("games", [])),
            "search": {
                "sims": config.arena_sims,
                "workers": config.arena_workers,
                "seed": config.arena_seed + (candidate_generation * 10_000),
                "max_moves": config.max_moves,
                "tau": 0.0,
                "root_noise": False,
            },
            "duration_seconds": _global_status.arena_seconds,
        }
        append_arena_history(config.arena_history_path, history_record)
        _global_status.last_arena_result = history_record
        progress_path = _arena_progress_path(config, candidate_id)
        if os.path.isfile(progress_path):
            _atomic_json(
                progress_path,
                {
                    "schema_version": 1,
                    "completed": True,
                    "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "candidate_id": candidate_id,
                    "candidate_sha256": candidate_hash,
                    "champion_sha256": champion_identity,
                    "decision": arena_decision,
                    "history_decision_id": history_record["decision_id"],
                },
            )
            _global_status.learner_state["arena_progress_path"] = progress_path
    _global_status.current_model = config.model_path
    return _finish_iteration()


def _train_loop_iteration_impl(
    config: TrainLoopConfig,
    status_callback: Optional[Callable[[str], None]],
) -> bool:
    global _global_status, _stop_requested

    from .device import describe_torch_device, resolve_torch_device
    from .evaluator import BatchedNeuralEvaluator
    from .model_io import (
        checkpoint_metadata,
        load_checkpoint,
        migrate_checkpoint_to_v4,
        save_checkpoint,
    )

    version = config.network_version.strip().lower()
    if version not in ("legacy", "v3", "v4"):
        raise ValueError("network_version must be 'legacy', 'v3', or 'v4'")
    validate_train_loop_config(config)
    configured_arena_games = resolve_arena_games(version, config.arena_games)

    device = resolve_torch_device(config.device)
    _global_status.active_device, _global_status.device_name = describe_torch_device(device)
    _global_status.network_version = version
    if _stop_requested:
        return _stop(status_callback)

    os.makedirs(config.data_dir, exist_ok=True)
    champion_exists = os.path.exists(config.model_path)
    if (
        version == "v4"
        and not champion_exists
        and config.bootstrap_model_path
        and os.path.exists(config.bootstrap_model_path)
    ):
        _global_status.phase = "migration"
        source_metadata = checkpoint_metadata(config.bootstrap_model_path, "cpu")
        source_version = str(source_metadata["network_version"])
        _notify(
            f"Bootstrapping generation-zero v4 from {source_version}: {config.bootstrap_model_path}",
            status_callback,
        )
        if source_version == "v3":
            migrate_checkpoint_to_v4(config.bootstrap_model_path, config.model_path)
        elif source_version == "v4":
            source = load_checkpoint(
                config.bootstrap_model_path,
                "cpu",
                expected_network_version="v4",
            )
            os.makedirs(os.path.dirname(config.model_path) or ".", exist_ok=True)
            save_checkpoint(
                config.model_path,
                source.model,
                "v4",
                generation=0,
                training_metadata={
                    "bootstrapped_from": os.path.normpath(config.bootstrap_model_path),
                    "source_generation": source.generation,
                    "source_sha256": file_sha256(config.bootstrap_model_path),
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                },
            )
        else:
            raise ValueError(
                f"v4 bootstrap requires v3 or v4 checkpoint, got {source_version}"
            )
        champion_exists = True
        snapshot = generation_snapshot_path(config.generation_dir, 0)
        if not os.path.exists(snapshot):
            os.makedirs(config.generation_dir, exist_ok=True)
            shutil.copy2(config.model_path, snapshot)
    champion_generation = 0
    if champion_exists:
        metadata = checkpoint_metadata(config.model_path, "cpu")
        actual_version = str(metadata["network_version"])
        if actual_version != version:
            raise ValueError(
                f"champion network version is {actual_version}, expected {version}; "
                "use a separate model/data directory"
            )
        champion_generation = int(metadata.get("generation", 0))
    _global_status.generation = champion_generation

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    jsonl_path = os.path.join(
        config.data_dir,
        f"sp_{timestamp}_{_global_status.iteration:04d}.jsonl",
    )
    use_champion = config.use_nn and champion_exists
    engine_label = "冠军网络 + MCTS" if use_champion else "基线 MCTS（启动阶段）"
    _global_status.phase = "selfplay"
    _global_status.batch_games_completed = 0
    _global_status.batch_games_total = config.games_per_batch
    _global_status.result_causes = {}
    _global_status.draw_causes = {}
    _global_status.evaluator_metrics = {}
    _notify(
        f"自对弈中（{config.games_per_batch} 局，{engine_label}，"
        f"{min(config.selfplay_workers, config.games_per_batch)} workers）...",
        status_callback,
    )

    sp_config = SelfPlayConfig(
        engine="mcts_nn" if use_champion else "mcts",
        sims=config.sims_per_move,
        max_moves=config.max_moves,
        tau_moves=config.tau_moves,
        tau_start=config.tau_start,
        tau_final=config.tau_final,
        model_path=config.model_path if use_champion else None,
        allow_model_fallback=False,
        device=str(device),
        network_version=version,
        should_stop=lambda: _stop_requested,
        store_planes=True,
        store_pi=True,
    )

    evaluator = None
    selfplay_started = time.perf_counter()
    batch_samples = 0
    source_model_sha256 = file_sha256(config.model_path) if champion_exists else None
    try:
        if use_champion:
            evaluator = BatchedNeuralEvaluator.from_path(
                config.model_path,
                device,
                expected_network_version=version,
                max_batch_size=config.inference_batch_size,
                max_wait_ms=config.inference_wait_ms,
                request_timeout_s=config.inference_request_timeout_s,
            )
        for game in iter_self_play_games(
            sp_config,
            config.games_per_batch,
            policy_fn=evaluator,
            workers=config.selfplay_workers,
            backend=config.selfplay_backend,
            process_options={
                "max_batch_size": config.inference_batch_size,
                "max_wait_ms": config.inference_wait_ms,
                "request_timeout_s": config.inference_request_timeout_s,
                "shutdown_timeout_s": config.worker_shutdown_timeout_s,
                "base_seed": _stable_seed(
                    _global_status.learner_state.get("run_id", "direct"),
                    champion_generation,
                    _global_status.iteration,
                    config.validation_seed,
                    "selfplay",
                ),
            },
            on_backend=lambda backend: setattr(
                _global_status, "effective_selfplay_backend", backend
            ),
        ):
            if game.get("aborted"):
                continue
            game_id = int(game.get("game_id", _global_status.batch_games_completed))
            run_id = str(_global_status.learner_state.get("run_id", "run"))
            game["replay_schema_version"] = 2
            game["game_uid"] = (
                f"{run_id}:iteration-{_global_status.iteration:06d}:game-{game_id:06d}"
            )
            game["source_generation"] = champion_generation
            game["source_model_sha256"] = source_model_sha256
            append_jsonl_game(jsonl_path, game)
            sample_count = len(game.get("records", []))
            batch_samples += sample_count
            _global_status.games_played += 1
            _global_status.batch_games_completed += 1
            _global_status.samples_collected += sample_count
            cause = str(game.get("result_cause") or "unknown")
            _global_status.result_causes[cause] = _global_status.result_causes.get(cause, 0) + 1
            if int(game.get("result", 0)) == 0:
                _global_status.draw_causes[cause] = _global_status.draw_causes.get(cause, 0) + 1
            _notify(
                f"自对弈 { _global_status.batch_games_completed}/{config.games_per_batch}，"
                f"本批累计 {batch_samples} 个局面",
                status_callback,
            )
    finally:
        if evaluator is not None:
            evaluator.close()
            _global_status.evaluator_metrics = evaluator.snapshot_metrics()
            evaluator = None
        _release_cuda(device)

    _global_status.selfplay_seconds = time.perf_counter() - selfplay_started
    _global_status.positions_per_second = batch_samples / max(_global_status.selfplay_seconds, 1e-9)
    if _stop_requested:
        return _stop(status_callback)

    return _run_learning_and_gate(
        config,
        version,
        device,
        champion_exists,
        champion_generation,
        configured_arena_games,
        status_callback,
    )

def train_loop_iteration(
    config: TrainLoopConfig,
    status_callback: Optional[Callable[[str], None]] = None,
) -> bool:
    """Run one guarded self-play, replay training, and promotion iteration."""
    global _global_status
    try:
        return _train_loop_iteration_impl(config, status_callback)
    except Exception as exc:
        _global_status.error = str(exc)
        _global_status.phase = "error"
        _global_status.running = False
        _notify(f"训练循环错误: {exc}", status_callback)
        return False


def prepare_train_loop(config: TrainLoopConfig) -> TrainLoopStatus:
    """Synchronously reserve a run so API start/stop requests cannot race."""
    global _global_status, _stop_requested
    validate_train_loop_config(config)
    _stop_requested = False
    _global_status = TrainLoopStatus(
        running=True,
        current_model=config.model_path,
        requested_device=config.device,
        network_version=config.network_version,
        decisive_replay_fraction=config.decisive_replay_fraction,
        effective_selfplay_backend=config.selfplay_backend,
    )
    return _global_status


def run_train_loop(
    config: TrainLoopConfig,
    status_callback: Optional[Callable[[str], None]] = None,
    preinitialized: bool = False,
) -> None:
    """Run the full training loop (blocking). Call in a background thread/task."""
    global _global_status, _stop_requested
    if not preinitialized:
        prepare_train_loop(config)
    run_identity = write_run_manifest(config)
    _global_status.learner_state = {
        "run_id": run_identity["run_id"],
        "manifest_path": config.run_manifest_path,
    }

    for _ in range(config.max_iterations):
        if not train_loop_iteration(config, status_callback):
            break

    _global_status.running = False
    if not _global_status.error and not _stop_requested:
        _global_status.phase = "complete"
        _notify("训练循环结束", status_callback)
