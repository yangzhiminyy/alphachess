from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import torch

from .nn import XQNet, XQNetV3


CHECKPOINT_FORMAT_VERSION = 3
SUPPORTED_NETWORK_VERSIONS = ("legacy", "v3")


@dataclass
class LoadedCheckpoint:
	model: torch.nn.Module
	network_version: str
	generation: int
	model_config: Dict[str, Any]
	training_metadata: Dict[str, Any]
	format_version: int


def create_model(network_version: str, model_config: Optional[Dict[str, Any]] = None) -> torch.nn.Module:
	version = (network_version or "legacy").strip().lower()
	config = dict(model_config or {})
	if version == "legacy":
		allowed = {key: config[key] for key in ("in_channels", "channels", "num_blocks") if key in config}
		return XQNet(**allowed)
	if version == "v3":
		return XQNetV3(**config)
	raise ValueError(f"unsupported network version: {network_version}")


def load_checkpoint(
	path: str,
	device: Any = "cpu",
	expected_network_version: Optional[str] = None,
) -> LoadedCheckpoint:
	payload = torch.load(path, map_location=device)
	if isinstance(payload, dict) and "state_dict" in payload and "network_version" in payload:
		version = str(payload["network_version"]).lower()
		model_config = dict(payload.get("model_config") or {})
		generation = int(payload.get("generation", 0))
		metadata = dict(payload.get("training_metadata") or {})
		format_version = int(payload.get("format_version", CHECKPOINT_FORMAT_VERSION))
		state_dict = payload["state_dict"]
	else:
		version = "legacy"
		model_config = {}
		generation = 0
		metadata = {}
		format_version = 1
		state_dict = payload
	if expected_network_version and version != expected_network_version.lower():
		raise ValueError(
			f"checkpoint network version is {version}, expected {expected_network_version}"
		)
	model = create_model(version, model_config).to(device)
	model.load_state_dict(state_dict)
	return LoadedCheckpoint(model, version, generation, model_config, metadata, format_version)


def save_checkpoint(
	path: str,
	model: torch.nn.Module,
	network_version: str,
	generation: int,
	training_metadata: Optional[Dict[str, Any]] = None,
) -> None:
	version = network_version.strip().lower()
	if version == "legacy":
		torch.save(model.state_dict(), path)
		return
	if version != "v3":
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
	torch.save(payload, path)


def checkpoint_metadata(path: str, device: Any = "cpu") -> Dict[str, Any]:
	payload = torch.load(path, map_location=device)
	if isinstance(payload, dict) and "state_dict" in payload and "network_version" in payload:
		return {
			"format_version": int(payload.get("format_version", CHECKPOINT_FORMAT_VERSION)),
			"network_version": str(payload["network_version"]).lower(),
			"generation": int(payload.get("generation", 0)),
			"model_config": dict(payload.get("model_config") or {}),
			"training_metadata": dict(payload.get("training_metadata") or {}),
		}
	return {
		"format_version": 1,
		"network_version": "legacy",
		"generation": 0,
		"model_config": {},
		"training_metadata": {},
	}
