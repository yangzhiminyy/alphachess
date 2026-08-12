from __future__ import annotations

from dataclasses import dataclass, field
import os
import tempfile
from typing import Any, Dict, Optional

import torch

from .nn import V4_INPUT_CHANNELS, XQNet, XQNetV3, XQNetV4


CHECKPOINT_FORMAT_VERSION = 5
SUPPORTED_NETWORK_VERSIONS = ("legacy", "v3", "v4")


@dataclass
class LoadedCheckpoint:
	model: torch.nn.Module
	network_version: str
	generation: int
	model_config: Dict[str, Any]
	training_metadata: Dict[str, Any]
	format_version: int
	optimizer_state_dict: Optional[Dict[str, Any]] = None
	scheduler_state_dict: Optional[Dict[str, Any]] = None
	trainer_state: Dict[str, Any] = field(default_factory=dict)


def create_model(network_version: str, model_config: Optional[Dict[str, Any]] = None) -> torch.nn.Module:
	version = (network_version or "legacy").strip().lower()
	config = dict(model_config or {})
	if version == "legacy":
		allowed = {key: config[key] for key in ("in_channels", "channels", "num_blocks") if key in config}
		return XQNet(**allowed)
	if version == "v3":
		return XQNetV3(**config)
	if version == "v4":
		return XQNetV4(**config)
	raise ValueError(f"unsupported network version: {network_version}")


def load_checkpoint(
	path: str,
	device: Any = "cpu",
	expected_network_version: Optional[str] = None,
) -> LoadedCheckpoint:
	# Always deserialize optional optimizer tensors on CPU. Inference callers
	# should not consume GPU memory merely because the checkpoint also carries
	# learner state.
	payload = torch.load(path, map_location="cpu")
	if isinstance(payload, dict) and "state_dict" in payload and "network_version" in payload:
		version = str(payload["network_version"]).lower()
		model_config = dict(payload.get("model_config") or {})
		generation = int(payload.get("generation", 0))
		metadata = dict(payload.get("training_metadata") or {})
		format_version = int(payload.get("format_version", CHECKPOINT_FORMAT_VERSION))
		state_dict = payload["state_dict"]
		optimizer_state_dict = payload.get("optimizer_state_dict")
		scheduler_state_dict = payload.get("scheduler_state_dict")
		trainer_state = dict(payload.get("trainer_state") or {})
	else:
		version = "legacy"
		model_config = {}
		generation = 0
		metadata = {}
		format_version = 1
		state_dict = payload
		optimizer_state_dict = None
		scheduler_state_dict = None
		trainer_state = {}
	if expected_network_version and version != expected_network_version.lower():
		raise ValueError(
			f"checkpoint network version is {version}, expected {expected_network_version}"
		)
	model = create_model(version, model_config)
	model.load_state_dict(state_dict)
	model = model.to(device)
	return LoadedCheckpoint(
		model=model,
		network_version=version,
		generation=generation,
		model_config=model_config,
		training_metadata=metadata,
		format_version=format_version,
		optimizer_state_dict=optimizer_state_dict,
		scheduler_state_dict=scheduler_state_dict,
		trainer_state=trainer_state,
	)


def _atomic_torch_save(payload: Any, path: str) -> None:
	"""Write a torch payload atomically within the destination directory."""
	directory = os.path.dirname(os.path.abspath(path))
	os.makedirs(directory, exist_ok=True)
	temporary_path = ""
	try:
		with tempfile.NamedTemporaryFile(
			dir=directory,
			prefix=f".{os.path.basename(path)}.",
			suffix=".tmp",
			delete=False,
		) as temporary:
			temporary_path = temporary.name
		torch.save(payload, temporary_path)
		os.replace(temporary_path, path)
		temporary_path = ""
	finally:
		if temporary_path and os.path.exists(temporary_path):
			os.remove(temporary_path)


def save_checkpoint(
	path: str,
	model: torch.nn.Module,
	network_version: str,
	generation: int,
	training_metadata: Optional[Dict[str, Any]] = None,
	optimizer_state_dict: Optional[Dict[str, Any]] = None,
	scheduler_state_dict: Optional[Dict[str, Any]] = None,
	trainer_state: Optional[Dict[str, Any]] = None,
) -> None:
	version = network_version.strip().lower()
	if version == "legacy":
		_atomic_torch_save(model.state_dict(), path)
		return
	if version not in ("v3", "v4"):
		raise ValueError(f"unsupported network version: {network_version}")
	model_config = dict(getattr(model, "model_config", {}))
	payload = {
		"format_version": CHECKPOINT_FORMAT_VERSION,
		"network_version": version,
		"generation": int(generation),
		"model_config": model_config,
		"state_dict": model.state_dict(),
		"training_metadata": dict(training_metadata or {}),
	}
	if optimizer_state_dict is not None:
		payload["optimizer_state_dict"] = optimizer_state_dict
	if scheduler_state_dict is not None:
		payload["scheduler_state_dict"] = scheduler_state_dict
	if trainer_state is not None:
		payload["trainer_state"] = dict(trainer_state)
	_atomic_torch_save(payload, path)


def migrate_checkpoint_to_v4(source_path: str, target_path: str) -> Dict[str, Any]:
	"""Create a generation-zero v4 checkpoint with predictions equivalent to v3."""
	if os.path.abspath(source_path) == os.path.abspath(target_path):
		raise ValueError("v4 migration source and target must be different files")
	if os.path.exists(target_path):
		raise FileExistsError(f"v4 migration target already exists: {target_path}")
	source = load_checkpoint(source_path, "cpu", expected_network_version="v3")
	target_config = dict(source.model_config)
	target_config["in_channels"] = V4_INPUT_CHANNELS
	target = create_model("v4", target_config)
	source_state = source.model.state_dict()
	target_state = target.state_dict()
	for name, target_tensor in target_state.items():
		source_tensor = source_state.get(name)
		if source_tensor is None:
			raise ValueError(f"v3 checkpoint is missing migration parameter {name}")
		if source_tensor.shape == target_tensor.shape:
			target_tensor.copy_(source_tensor)
		elif name == "stem.weight" and source_tensor.shape[1] < target_tensor.shape[1]:
			target_tensor.zero_()
			target_tensor[:, : source_tensor.shape[1]].copy_(source_tensor)
		else:
			raise ValueError(
				f"cannot migrate parameter {name}: {tuple(source_tensor.shape)} -> {tuple(target_tensor.shape)}"
			)
	target.load_state_dict(target_state)
	os.makedirs(os.path.dirname(target_path) or ".", exist_ok=True)
	save_checkpoint(
		target_path,
		target,
		"v4",
		generation=0,
		training_metadata={
			"migrated_from": os.path.normpath(source_path),
			"source_network_version": source.network_version,
			"source_generation": source.generation,
		},
	)
	return checkpoint_metadata(target_path)


def checkpoint_metadata(path: str, device: Any = "cpu") -> Dict[str, Any]:
	payload = torch.load(path, map_location="cpu")
	if isinstance(payload, dict) and "state_dict" in payload and "network_version" in payload:
		return {
			"format_version": int(payload.get("format_version", CHECKPOINT_FORMAT_VERSION)),
			"network_version": str(payload["network_version"]).lower(),
			"generation": int(payload.get("generation", 0)),
			"model_config": dict(payload.get("model_config") or {}),
			"training_metadata": dict(payload.get("training_metadata") or {}),
			"has_optimizer_state": payload.get("optimizer_state_dict") is not None,
			"has_scheduler_state": payload.get("scheduler_state_dict") is not None,
			"trainer_state": dict(payload.get("trainer_state") or {}),
		}
	return {
		"format_version": 1,
		"network_version": "legacy",
		"generation": 0,
		"model_config": {},
		"training_metadata": {},
		"has_optimizer_state": False,
		"has_scheduler_state": False,
		"trainer_state": {},
	}
