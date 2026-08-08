from __future__ import annotations

import os
from typing import Optional, Tuple


SUPPORTED_DEVICE_FORMS = "auto, cpu, cuda, or cuda:<index>"


def resolve_torch_device(requested: Optional[str] = "auto"):
	"""Resolve and validate the torch device used by the training pipeline."""
	import torch

	raw = requested if requested not in (None, "") else os.getenv("ALPHACHESS_DEVICE", "auto")
	value = str(raw).strip().lower()
	if value == "auto":
		value = "cuda:0" if torch.cuda.is_available() else "cpu"
	elif value == "cuda":
		value = "cuda:0"

	if value == "cpu":
		return torch.device("cpu")
	if not value.startswith("cuda:"):
		raise ValueError(f"unsupported device {raw!r}; expected {SUPPORTED_DEVICE_FORMS}")

	try:
		index = int(value.split(":", 1)[1])
	except (TypeError, ValueError) as exc:
		raise ValueError(f"invalid CUDA device {raw!r}; expected cuda:<index>") from exc
	if index < 0:
		raise ValueError("CUDA device index must be non-negative")
	if not torch.cuda.is_available():
		raise RuntimeError(
			"CUDA was requested but this PyTorch build cannot use it. "
			"Install requirements-gpu.txt and restart the Python service."
		)
	device_count = torch.cuda.device_count()
	if index >= device_count:
		raise RuntimeError(f"CUDA device cuda:{index} does not exist; detected {device_count} device(s)")
	return torch.device(f"cuda:{index}")


def describe_torch_device(device) -> Tuple[str, str]:
	"""Return stable status strings for a resolved torch device."""
	import torch

	resolved = torch.device(device)
	if resolved.type == "cuda":
		index = 0 if resolved.index is None else resolved.index
		return f"cuda:{index}", torch.cuda.get_device_name(index)
	return "cpu", "CPU"
