from __future__ import annotations

import gc
import json
import os
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from .selfplay import SelfPlayConfig, append_jsonl_game, iter_self_play_games


@dataclass
class TrainLoopConfig:
    games_per_batch: int = 10
    sims_per_move: int = 100
    max_moves: int = 150
    tau_moves: int = 30
    tau_start: float = 1.0
    tau_final: float = 0.25
    selfplay_workers: int = 8
    inference_batch_size: int = 8
    inference_wait_ms: float = 2.0
    train_epochs: int = 3
    train_batch_size: int = 128
    train_lr: float = 1e-3
    max_iterations: int = 100
    network_version: str = "v3"
    model_path: str = "models/v3/latest.pt"
    data_dir: str = "data/v3"
    use_nn: bool = True
    replay_window_files: int = 20
    replay_max_samples: int = 50_000
    arena_games: int = 4
    arena_sims: int = 50
    promotion_threshold: float = 0.55
    warmup_generations: int = 3
    device: str = "auto"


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
    result_causes: Dict[str, int] = field(default_factory=dict)
    draw_causes: Dict[str, int] = field(default_factory=dict)
    last_train_loss: float = 0.0
    current_model: str = ""
    candidate_model: str = ""
    candidate_score: Optional[float] = None
    promoted: Optional[bool] = None
    requested_device: str = "auto"
    active_device: str = ""
    device_name: str = ""
    network_version: str = "v3"
    selfplay_seconds: float = 0.0
    training_seconds: float = 0.0
    arena_seconds: float = 0.0
    positions_per_second: float = 0.0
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
            "result_causes": dict(self.result_causes),
            "draw_causes": dict(self.draw_causes),
            "last_train_loss": self.last_train_loss,
            "current_model": self.current_model,
            "candidate_model": self.candidate_model,
            "candidate_score": self.candidate_score,
            "promoted": self.promoted,
            "requested_device": self.requested_device,
            "active_device": self.active_device,
            "device_name": self.device_name,
            "network_version": self.network_version,
            "selfplay_seconds": self.selfplay_seconds,
            "training_seconds": self.training_seconds,
            "arena_seconds": self.arena_seconds,
            "positions_per_second": self.positions_per_second,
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
    expected_channels = 18 if expected == "v3" else 15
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


def should_promote(
    candidate_score: Optional[float],
    threshold: float,
    champion_exists: bool,
    arena_games: int,
) -> bool:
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


def _train_loop_iteration_impl(
    config: TrainLoopConfig,
    status_callback: Optional[Callable[[str], None]],
) -> bool:
    global _global_status, _stop_requested

    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torch.optim as optim
    from torch.utils.data import DataLoader, Dataset

    from . import constants as C
    from .device import describe_torch_device, resolve_torch_device
    from .evaluator import BatchedNeuralEvaluator
    from .model_io import checkpoint_metadata, create_model, load_checkpoint, save_checkpoint

    version = config.network_version.strip().lower()
    if version not in ("legacy", "v3"):
        raise ValueError("network_version must be 'legacy' or 'v3'")
    if config.games_per_batch <= 0:
        raise ValueError("games_per_batch must be positive")

    device = resolve_torch_device(config.device)
    _global_status.active_device, _global_status.device_name = describe_torch_device(device)
    _global_status.network_version = version
    if _stop_requested:
        return _stop(status_callback)

    os.makedirs(config.data_dir, exist_ok=True)
    champion_exists = os.path.exists(config.model_path)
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
    _global_status.candidate_score = None
    _global_status.promoted = None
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
    try:
        if use_champion:
            evaluator = BatchedNeuralEvaluator.from_path(
                config.model_path,
                device,
                expected_network_version=version,
                max_batch_size=config.inference_batch_size,
                max_wait_ms=config.inference_wait_ms,
            )
        for game in iter_self_play_games(
            sp_config,
            config.games_per_batch,
            policy_fn=evaluator,
            workers=config.selfplay_workers,
        ):
            if game.get("aborted"):
                continue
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
            _global_status.evaluator_metrics = evaluator.snapshot_metrics()
            evaluator.close()
            evaluator = None
        _release_cuda(device)

    _global_status.selfplay_seconds = time.perf_counter() - selfplay_started
    _global_status.positions_per_second = batch_samples / max(_global_status.selfplay_seconds, 1e-9)
    if _stop_requested:
        return _stop(status_callback)

    records = load_replay_records(
        config.data_dir,
        max_files=config.replay_window_files,
        max_samples=config.replay_max_samples,
        expected_network_version=version,
    )
    _global_status.replay_samples = len(records)
    if not records:
        raise RuntimeError("self-play completed but the replay window contains no training records")
    _global_status.phase = "training"
    _notify(
        f"训练候选模型中（{len(records)} samples，{config.train_epochs} epochs）...",
        status_callback,
    )

    expected_channels = 18 if version == "v3" else 15

    class XQDataset(Dataset):
        def __init__(self, replay_records):
            self.records = replay_records

        def __len__(self):
            return len(self.records)

        def __getitem__(self, index):
            record = self.records[index]
            planes = record["planes"]
            if len(planes) != expected_channels:
                raise ValueError(
                    f"record {index} must contain {expected_channels} planes for {version}"
                )
            tensor_planes = torch.tensor(planes, dtype=torch.float32)
            if tensor_planes.numel() != expected_channels * C.NUM_SQUARES:
                raise ValueError(f"record {index} has an invalid observation shape")
            tensor_planes = tensor_planes.reshape(expected_channels, C.RANKS, C.FILES)
            policy = torch.zeros(C.NUM_SQUARES * C.NUM_SQUARES, dtype=torch.float32)
            for action, probability in record.get("pi", {}).items():
                policy[int(action)] = float(probability)
            policy_sum = policy.sum()
            if policy_sum > 0:
                policy /= policy_sum
            return tensor_planes, policy, torch.tensor(float(record["z"]), dtype=torch.float32)

    dataset = XQDataset(records)
    loader = DataLoader(
        dataset,
        batch_size=config.train_batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )
    if champion_exists:
        loaded = load_checkpoint(config.model_path, device, expected_network_version=version)
        model = loaded.model
    else:
        model = create_model(version).to(device)

    optimizer = optim.Adam(model.parameters(), lr=config.train_lr, weight_decay=1e-4)
    criterion_value = nn.MSELoss()
    total_loss = 0.0
    batches_trained = 0
    training_started = time.perf_counter()
    for _ in range(config.train_epochs):
        if _stop_requested:
            break
        model.train()
        for planes, pi_target, z_target in loader:
            planes = planes.to(device, non_blocking=True)
            pi_target = pi_target.to(device, non_blocking=True)
            z_target = z_target.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, value = model(planes)
            loss_policy = -(pi_target * F.log_softmax(logits, dim=1)).sum(dim=1).mean()
            loss_value = criterion_value(value, z_target)
            loss = loss_policy + loss_value
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches_trained += 1
    _global_status.training_seconds = time.perf_counter() - training_started
    if _stop_requested:
        return _stop(status_callback)

    avg_loss = total_loss / max(1, batches_trained)
    _global_status.last_train_loss = avg_loss
    os.makedirs(os.path.dirname(config.model_path) or ".", exist_ok=True)
    candidate_path = _candidate_path(config.model_path)
    candidate_generation = champion_generation + 1
    save_checkpoint(
        candidate_path,
        model,
        version,
        generation=candidate_generation,
        training_metadata={
            "iteration": _global_status.iteration,
            "replay_samples": len(records),
            "loss": avg_loss,
            "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        },
    )
    _global_status.candidate_model = candidate_path
    del model, optimizer, loader, dataset
    _release_cuda(device)

    warmup_promotion = (
        version == "v3"
        and candidate_generation <= max(0, config.warmup_generations)
    )
    candidate_score: Optional[float] = None
    effective_arena_games = 0 if warmup_promotion else config.arena_games
    arena_started = time.perf_counter()
    if champion_exists and effective_arena_games > 0:
        _global_status.phase = "arena"
        _notify(f"候选模型竞技评估中（{effective_arena_games} games）...", status_callback)
        from scripts.arena import arena

        arena_games = effective_arena_games if effective_arena_games % 2 == 0 else effective_arena_games + 1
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
    _global_status.arena_seconds = time.perf_counter() - arena_started
    _global_status.candidate_score = candidate_score

    promoted = should_promote(
        candidate_score,
        config.promotion_threshold,
        champion_exists,
        effective_arena_games,
    )
    _global_status.promoted = promoted
    _global_status.phase = "promotion"
    if promoted:
        apply_promotion_decision(candidate_path, config.model_path, True)
        _global_status.generation = candidate_generation
        reason = "（预热阶段）" if warmup_promotion and champion_exists else ""
        _notify(
            f"候选模型已晋级{reason}，loss: {avg_loss:.4f}, score: {candidate_score}",
            status_callback,
        )
    else:
        _notify(
            f"候选模型未晋级，冠军保持不变，loss: {avg_loss:.4f}, score: {candidate_score:.3f}",
            status_callback,
        )
    _global_status.current_model = config.model_path
    _global_status.iteration += 1
    _global_status.phase = "iteration_complete"
    return True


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


def run_train_loop(
    config: TrainLoopConfig,
    status_callback: Optional[Callable[[str], None]] = None,
) -> None:
    """Run the full training loop (blocking). Call in a background thread/task."""
    global _global_status, _stop_requested
    _stop_requested = False
    _global_status = TrainLoopStatus(
        running=True,
        current_model=config.model_path,
        requested_device=config.device,
        network_version=config.network_version,
    )

    for _ in range(config.max_iterations):
        if not train_loop_iteration(config, status_callback):
            break

    _global_status.running = False
    if not _global_status.error and not _stop_requested:
        _global_status.phase = "complete"
        _notify("训练循环结束", status_callback)
