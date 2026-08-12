#!/usr/bin/env python3
"""Run an isolated, restart-aware v4.1 training smoke test.

The module intentionally imports torch and AlphaChess only inside ``main``'s
call tree.  Windows ``spawn`` actors import this file as ``__mp_main__``; keeping
those imports lazy lets the actor configure its CPU-only runtime before torch is
loaded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback
from typing import Any, Dict, Iterable


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("must be a non-negative integer")
    return parsed


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run real v4.1 self-play and learning in an isolated directory, "
            "then verify checkpoint restart recovery and audit artifacts."
        )
    )
    parser.add_argument("--iterations", type=_positive_int, default=2)
    parser.add_argument("--games", type=_positive_int, default=2)
    parser.add_argument("--device", default="cpu", help="cpu, cuda, cuda:0, or auto")
    parser.add_argument(
        "--backend",
        choices=("process", "thread", "auto"),
        default="process",
        help="Self-play backend. The default explicitly exercises Windows spawn.",
    )
    parser.add_argument("--workers", type=_positive_int, default=2)
    parser.add_argument("--sims", type=_non_negative_int, default=0)
    parser.add_argument("--max-moves", type=_positive_int, default=1)
    parser.add_argument(
        "--work-dir",
        type=Path,
        help=(
            "Retain artifacts in this empty directory. Without this option a "
            "TemporaryDirectory is used and removed after verification."
        ),
    )
    return parser


def _candidate_path(model_path: Path) -> Path:
    suffix = model_path.suffix or ".pt"
    stem = model_path.name[: -len(model_path.suffix)] if model_path.suffix else model_path.name
    return model_path.with_name(f"{stem}.candidate{suffix}")


def _is_within(path: Path, directory: Path) -> bool:
    try:
        path.resolve().relative_to(directory.resolve())
        return True
    except ValueError:
        return False


def _tree_metadata_snapshot(path: Path) -> Dict[str, Any]:
    """Fingerprint names and metadata without hashing large trusted models/replay."""
    resolved = path.resolve()
    if not resolved.exists():
        return {
            "path": str(resolved),
            "exists": False,
            "files": 0,
            "directories": 0,
            "bytes": 0,
            "fingerprint": None,
        }

    digest = hashlib.sha256()
    file_count = 0
    directory_count = 0
    byte_count = 0
    for current, directory_names, file_names in os.walk(resolved, followlinks=False):
        directory_names.sort()
        file_names.sort()
        current_path = Path(current)
        for name in directory_names:
            entry = current_path / name
            stat = entry.lstat()
            relative = entry.relative_to(resolved).as_posix()
            digest.update(
                f"D\0{relative}\0{stat.st_mode}\0{stat.st_mtime_ns}\n".encode("utf-8")
            )
            directory_count += 1
        for name in file_names:
            entry = current_path / name
            stat = entry.lstat()
            relative = entry.relative_to(resolved).as_posix()
            digest.update(
                (
                    f"F\0{relative}\0{stat.st_mode}\0{stat.st_size}\0"
                    f"{stat.st_mtime_ns}\n"
                ).encode("utf-8")
            )
            file_count += 1
            byte_count += int(stat.st_size)
    return {
        "path": str(resolved),
        "exists": True,
        "files": file_count,
        "directories": directory_count,
        "bytes": byte_count,
        "fingerprint": digest.hexdigest(),
    }


def _trusted_snapshots() -> Dict[str, Dict[str, Any]]:
    return {
        "models/v4": _tree_metadata_snapshot(REPOSITORY_ROOT / "models" / "v4"),
        "data/v4": _tree_metadata_snapshot(REPOSITORY_ROOT / "data" / "v4"),
    }


def _all_true(checks: Dict[str, bool]) -> bool:
    return bool(checks) and all(value is True for value in checks.values())


def _build_config(workspace: Path, args: argparse.Namespace):
    from xq.train_loop import TrainLoopConfig

    model_dir = workspace / "models" / "v4_1"
    data_dir = workspace / "data" / "selfplay_v4_1"
    maximum_positions = max(16, args.iterations * args.games * args.max_moves)
    return TrainLoopConfig(
        games_per_batch=args.games,
        sims_per_move=args.sims,
        max_moves=args.max_moves,
        tau_moves=args.max_moves,
        tau_start=1.0,
        tau_final=1.0,
        selfplay_workers=args.workers,
        selfplay_backend=args.backend,
        inference_batch_size=max(1, min(args.games, args.workers)),
        inference_wait_ms=1.0,
        inference_request_timeout_s=30.0,
        worker_shutdown_timeout_s=10.0,
        train_epochs=1,
        train_batch_size=min(8, maximum_positions),
        train_lr=3e-4,
        train_min_lr=3e-5,
        train_warmup_steps=0,
        train_decay_steps=20,
        validation_fraction=0.0,
        mirror_probability=0.0,
        max_iterations=1,
        network_version="v4",
        model_path=str(model_dir / "latest.pt"),
        data_dir=str(data_dir),
        bootstrap_model_path=None,
        use_nn=True,
        replay_window_files=max(4, args.iterations + 1),
        replay_max_samples=maximum_positions,
        replay_max_positions_per_game=args.max_moves,
        arena_games=2,
        arena_sims=0,
        # The candidate must remain pending for every requested invocation so
        # that the next invocation is forced to restore it from disk.
        arena_interval_batches=args.iterations + 1,
        arena_workers=max(1, min(args.games, args.workers)),
        arena_checkpoints=(2,),
        arena_accept_thresholds=(1.0,),
        arena_reject_thresholds=(0.0,),
        warmup_generations=0,
        generation_dir=str(model_dir / "generations"),
        arena_history_path=str(model_dir / "arena_history.jsonl"),
        run_manifest_path=str(model_dir / "run_manifest.json"),
        rejected_dir=str(model_dir / "rejected"),
        device=args.device,
    )


def _configured_artifact_paths(config: Any, candidate_path: Path) -> Iterable[Path]:
    for field_name in (
        "model_path",
        "data_dir",
        "generation_dir",
        "arena_history_path",
        "run_manifest_path",
        "rejected_dir",
    ):
        yield Path(getattr(config, field_name))
    yield candidate_path


def _create_tiny_champion(config: Any) -> Dict[str, Any]:
    import shutil
    import torch

    from xq.model_io import save_checkpoint
    from xq.nn import XQNetV4
    from xq.train_loop import file_sha256, generation_snapshot_path

    torch.manual_seed(20260812)
    champion = XQNetV4(channels=4, num_blocks=0, policy_channels=2, policy_hidden=8)
    Path(config.model_path).parent.mkdir(parents=True, exist_ok=True)
    save_checkpoint(
        config.model_path,
        champion,
        "v4",
        generation=0,
        training_metadata={"purpose": "isolated-v4.1-smoke"},
    )
    snapshot_path = Path(generation_snapshot_path(config.generation_dir, 0))
    snapshot_path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config.model_path, snapshot_path)
    champion_hash = file_sha256(config.model_path)
    return {
        "path": str(Path(config.model_path).resolve()),
        "generation": 0,
        "sha256_before": champion_hash,
        "snapshot_path": str(snapshot_path.resolve()),
        "snapshot_sha256": file_sha256(str(snapshot_path)),
    }


def _run_isolated_smoke(workspace: Path, args: argparse.Namespace) -> Dict[str, Any]:
    from xq.model_io import load_checkpoint
    from xq.replay import load_replay_games
    from xq.train_loop import file_sha256, get_status, run_train_loop

    config = _build_config(workspace, args)
    candidate_path = _candidate_path(Path(config.model_path))
    artifact_paths = tuple(_configured_artifact_paths(config, candidate_path))
    isolated_paths = all(_is_within(path, workspace) for path in artifact_paths)
    if not isolated_paths:
        raise ValueError("one or more smoke artifact paths escape the isolated workspace")

    champion = _create_tiny_champion(config)
    iteration_records = []
    for invocation in range(1, args.iterations + 1):
        # Each call prepares a fresh run status and manifest identity. Persistent
        # learner state can therefore come only from the on-disk candidate.
        run_train_loop(config)
        status = get_status().to_dict()
        if status.get("error") or status.get("phase") != "complete":
            raise RuntimeError(
                f"training invocation {invocation} failed: "
                f"phase={status.get('phase')!r}, error={status.get('error')!r}"
            )
        if not candidate_path.is_file():
            raise RuntimeError(f"training invocation {invocation} did not save a candidate")

        candidate = load_checkpoint(
            str(candidate_path),
            "cpu",
            expected_network_version="v4",
        )
        trainer_state = dict(candidate.trainer_state)
        learner_state = dict(status.get("learner_state") or {})
        iteration_records.append(
            {
                "invocation": invocation,
                "run_id": learner_state.get("run_id"),
                "phase": status.get("phase"),
                "active_device": status.get("active_device"),
                "effective_selfplay_backend": status.get("effective_selfplay_backend"),
                "games_completed": status.get("batch_games_completed"),
                "positions": status.get("samples_collected"),
                "positions_per_second": status.get("positions_per_second"),
                "selfplay_seconds": status.get("selfplay_seconds"),
                "training_seconds": status.get("training_seconds"),
                "evaluator_metrics": status.get("evaluator_metrics"),
                "resume_reason": learner_state.get("resume_reason"),
                "candidate": {
                    "path": str(candidate_path.resolve()),
                    "format_version": candidate.format_version,
                    "network_version": candidate.network_version,
                    "generation": candidate.generation,
                    "candidate_id": trainer_state.get("candidate_id"),
                    "candidate_batches": trainer_state.get("candidate_batches"),
                    "global_step": trainer_state.get("global_step"),
                    "source_champion_identity": trainer_state.get(
                        "source_champion_identity"
                    ),
                    "has_optimizer_state": candidate.optimizer_state_dict is not None,
                    "has_scheduler_state": candidate.scheduler_state_dict is not None,
                },
                "arena_decision": status.get("arena_decision"),
            }
        )
        del candidate

    with open(config.run_manifest_path, encoding="utf-8") as source:
        manifest = json.load(source)
    manifest_runs = list(manifest.get("runs") or [])
    manifest_run_ids = [str(run.get("run_id") or "") for run in manifest_runs]
    manifest_path_fields = (
        "model_path",
        "data_dir",
        "generation_dir",
        "arena_history_path",
        "run_manifest_path",
        "rejected_dir",
    )
    manifest_paths_isolated = all(
        _is_within(Path(run["config"][field_name]), workspace)
        for run in manifest_runs
        for field_name in manifest_path_fields
    )

    replay_games = load_replay_games(
        config.data_dir,
        max_files=config.replay_window_files,
        expected_network_version="v4",
    )
    replay_game_ids = [game.game_id for game in replay_games]
    candidate_metadata = [record["candidate"] for record in iteration_records]
    candidate_ids = [str(record.get("candidate_id") or "") for record in candidate_metadata]
    candidate_batches = [int(record.get("candidate_batches") or 0) for record in candidate_metadata]
    global_steps = [int(record.get("global_step") or 0) for record in candidate_metadata]
    resume_reasons = [str(record.get("resume_reason") or "") for record in iteration_records]
    champion_hash_after = file_sha256(config.model_path)
    expected_replay_games = args.iterations * args.games

    checks = {
        "artifact_paths_isolated": isolated_paths and manifest_paths_isolated,
        "champion_unchanged": (
            champion_hash_after == champion["sha256_before"] == champion["snapshot_sha256"]
        ),
        "candidate_format5": all(record["format_version"] == 5 for record in candidate_metadata),
        "candidate_generation_is_one": all(
            record["generation"] == 1 for record in candidate_metadata
        ),
        "learner_state_present": all(
            record["has_optimizer_state"] and record["has_scheduler_state"]
            for record in candidate_metadata
        ),
        "candidate_identity_persisted": (
            bool(candidate_ids) and bool(candidate_ids[0]) and len(set(candidate_ids)) == 1
        ),
        "candidate_batches_contiguous": candidate_batches
        == list(range(1, args.iterations + 1)),
        "global_step_monotonic": (
            bool(global_steps)
            and global_steps[0] > 0
            and all(current > previous for previous, current in zip(global_steps, global_steps[1:]))
        ),
        "restart_restored": (
            resume_reasons[0] == "fresh_candidate"
            and all(reason == "restored" for reason in resume_reasons[1:])
        ),
        "manifest_runs_complete": (
            manifest.get("schema_version") == 1
            and len(manifest_runs) == args.iterations
            and all(manifest_run_ids)
            and len(set(manifest_run_ids)) == args.iterations
        ),
        "replay_games_complete": (
            len(replay_games) == expected_replay_games
            and len(set(replay_game_ids)) == expected_replay_games
            and all(game.replay_schema_version == 2 for game in replay_games)
            and all(0 < game.length <= args.max_moves for game in replay_games)
        ),
        "requested_backend_used": all(
            record["effective_selfplay_backend"] == args.backend
            for record in iteration_records
        )
        if args.backend != "auto"
        else all(record["effective_selfplay_backend"] in ("process", "thread") for record in iteration_records),
        "arena_deferred": all(
            (record.get("arena_decision") or {}).get("decision") == "pending"
            for record in iteration_records
        ),
    }

    champion["sha256_after"] = champion_hash_after
    return {
        "schema_version": 1,
        "ok": _all_true(checks),
        "workspace": str(workspace.resolve()),
        "config": {
            "iterations": args.iterations,
            "games_per_iteration": args.games,
            "device": args.device,
            "backend": args.backend,
            "workers": args.workers,
            "simulations_per_move": args.sims,
            "max_moves": args.max_moves,
        },
        "checks": checks,
        "champion": champion,
        "candidate_path": str(candidate_path.resolve()),
        "iterations": iteration_records,
        "manifest": {
            "path": str(Path(config.run_manifest_path).resolve()),
            "schema_version": manifest.get("schema_version"),
            "run_count": len(manifest_runs),
            "run_ids": manifest_run_ids,
        },
        "replay": {
            "directory": str(Path(config.data_dir).resolve()),
            "expected_games": expected_replay_games,
            "completed_games": len(replay_games),
            "game_ids": replay_game_ids,
            "schema_versions": sorted({game.replay_schema_version for game in replay_games}),
        },
    }


def _execute(args: argparse.Namespace) -> Dict[str, Any]:
    trusted_before = _trusted_snapshots()
    temporary_workspace = args.work_dir is None
    if temporary_workspace:
        with tempfile.TemporaryDirectory(prefix="alphachess-v41-smoke-") as directory:
            workspace = Path(directory).resolve()
            result = _run_isolated_smoke(workspace, args)
        workspace_exists_after_cleanup = workspace.exists()
    else:
        workspace = args.work_dir.expanduser().resolve()
        if workspace.exists() and any(workspace.iterdir()):
            raise ValueError(f"--work-dir must be empty: {workspace}")
        workspace.mkdir(parents=True, exist_ok=True)
        result = _run_isolated_smoke(workspace, args)
        workspace_exists_after_cleanup = workspace.exists()

    trusted_after = _trusted_snapshots()
    trusted_unchanged = trusted_before == trusted_after
    result["checks"]["trusted_v4_paths_unchanged"] = trusted_unchanged
    result["ok"] = _all_true(result["checks"])
    result["temporary_workspace"] = temporary_workspace
    result["workspace_retained"] = not temporary_workspace
    result["workspace_exists_after_cleanup"] = workspace_exists_after_cleanup
    result["trusted_paths"] = {
        "unchanged": trusted_unchanged,
        "before": trusted_before,
        "after": trusted_after,
    }
    return result


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        result = _execute(args)
    except Exception as exc:
        result = {
            "schema_version": 1,
            "ok": False,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0 if result.get("ok") is True else 1


if __name__ == "__main__":
    raise SystemExit(main())
