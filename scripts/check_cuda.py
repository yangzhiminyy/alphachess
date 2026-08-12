#!/usr/bin/env python3
"""Verify that CUDA is usable by AlphaChess, including a real model forward pass."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def main() -> int:
	parser = argparse.ArgumentParser(description="Verify AlphaChess CUDA execution")
	parser.add_argument("--device", default="cuda", help="Device to verify (default: cuda)")
	parser.add_argument("--model", default=None, help="Optional wrapped v4/v3 or raw legacy checkpoint")
	args = parser.parse_args()

	import torch
	from xq.device import describe_torch_device, resolve_torch_device
	from xq.model_io import create_model, load_checkpoint
	from xq.nn import state_to_tensor
	from xq.state import GameState

	print(f"torch={torch.__version__}")
	print(f"torch.version.cuda={torch.version.cuda}")
	print(f"cuda_available={torch.cuda.is_available()}")
	print(f"cuda_device_count={torch.cuda.device_count()}")
	device = resolve_torch_device(args.device)
	device_id, device_name = describe_torch_device(device)
	print(f"active_device={device_id}")
	print(f"device_name={device_name}")

	network_version = "v4"
	if args.model:
		checkpoint = load_checkpoint(args.model, device)
		model = checkpoint.model
		network_version = checkpoint.network_version
	else:
		model = create_model(network_version).to(device)
	model.eval()
	state = GameState()
	state.setup_starting_position()
	observation = state_to_tensor(state, network_version=network_version).unsqueeze(0).to(device)
	with torch.inference_mode():
		policy, value = model(observation)
	if device.type == "cuda":
		torch.cuda.synchronize(device)
		print(f"memory_allocated_mb={torch.cuda.memory_allocated(device) / (1024 ** 2):.2f}")
	print(f"policy_device={policy.device}")
	print(f"value_device={value.device}")
	print(f"policy_shape={tuple(policy.shape)}")
	print(f"network_version={network_version}")
	print("cuda_check=OK")
	return 0


if __name__ == "__main__":
	raise SystemExit(main())
