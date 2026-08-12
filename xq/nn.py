from __future__ import annotations

from typing import Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import constants as C

# Import generic framework
try:
	from alphazero.network import PolicyValueNet, NetworkConfig, create_xiangqi_net
	_HAS_GENERIC = True
except ImportError:
	_HAS_GENERIC = False


LEGACY_INPUT_CHANNELS = 15
V3_INPUT_CHANNELS = 18
V4_INPUT_CHANNELS = 20
V4_PLY_REFERENCE = 150
V4_NO_CAPTURE_REFERENCE = 120


def state_to_planes_v3(state) -> List[List[float]]:
	"""Return current-board planes plus repetition and previous-move context."""
	planes: List[List[float]] = [list(map(float, plane)) for plane in state.to_planes()]
	occurrences = sum(1 for key in state.history if key == state.zkey)
	repetition_value = min(max(occurrences - 1, 0), 2) / 2.0
	planes.append([repetition_value] * C.NUM_SQUARES)
	last_from = [0.0] * C.NUM_SQUARES
	last_to = [0.0] * C.NUM_SQUARES
	if state.undo_stack:
		last_move = state.undo_stack[-1]
		last_from[last_move.from_sq] = 1.0
		last_to[last_move.to_sq] = 1.0
	planes.extend((last_from, last_to))
	return planes


def state_to_planes_v4(state) -> List[List[float]]:
	"""Add observable game progress to the v3 repetition/last-move planes."""
	planes = state_to_planes_v3(state)
	ply = max(0, len(state.history) - 1)
	no_capture_plies = 0
	for captured in reversed(state.history_capture[1:]):
		if captured:
			break
		no_capture_plies += 1
	ply_value = min(ply / V4_PLY_REFERENCE, 1.0)
	no_capture_value = min(no_capture_plies / V4_NO_CAPTURE_REFERENCE, 1.0)
	planes.append([ply_value] * C.NUM_SQUARES)
	planes.append([no_capture_value] * C.NUM_SQUARES)
	return planes


def observation_planes(state, network_version: str = "legacy") -> List[List[float]]:
	version = (network_version or "legacy").strip().lower()
	if version == "v4":
		return state_to_planes_v4(state)
	if version == "v3":
		return state_to_planes_v3(state)
	if version != "legacy":
		raise ValueError(f"unsupported network version: {network_version}")
	return [list(map(float, plane)) for plane in state.to_planes()]


def state_to_tensor(state, history_k: int = 1, network_version: str = "legacy") -> torch.Tensor:
	"""Convert GameState to input tensor of shape [C,H,W] where H=10, W=9.
	Currently uses 15 planes (14 pieces + 1 side-to-move). History stacking is stubbed (k=1).
	"""
	if history_k != 1:
		raise ValueError("history_k stacking is not supported; use a versioned observation for history features")
	planes = observation_planes(state, network_version)
	return torch.tensor(planes, dtype=torch.float32).reshape(len(planes), C.RANKS, C.FILES)


class XQNet(nn.Module):
	"""Simple CNN policy-value net for 9x10 Xiangqi.
	Policy head outputs 8100 logits (from-to), value head outputs scalar in [-1,1].
	
	This is the legacy implementation. For new code, use create_xiangqi_net() from alphazero.network.
	"""

	def __init__(self, in_channels: int = 15, channels: int = 64, num_blocks: int = 3) -> None:
		super().__init__()
		self.stem = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
		self.blocks = nn.ModuleList([
			ResidualBlock(channels) for _ in range(num_blocks)
		])
		# Policy head
		self.p_conv = nn.Conv2d(channels, 32, kernel_size=1)
		self.p_fc = nn.Linear(32 * C.RANKS * C.FILES, C.NUM_SQUARES * C.NUM_SQUARES)
		# Value head
		self.v_conv = nn.Conv2d(channels, 32, kernel_size=1)
		self.v_fc1 = nn.Linear(32 * C.RANKS * C.FILES, 128)
		self.v_fc2 = nn.Linear(128, 1)

	def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
		x = F.relu(self.stem(x))
		for blk in self.blocks:
			x = blk(x)
		# Policy
		p = F.relu(self.p_conv(x))
		p = p.view(p.size(0), -1)
		p = self.p_fc(p)
		# Value
		v = F.relu(self.v_conv(x))
		v = v.view(v.size(0), -1)
		v = F.relu(self.v_fc1(v))
		v = torch.tanh(self.v_fc2(v))
		return p, v.squeeze(-1)


class XQNetV3(nn.Module):
	"""Compact history-aware Xiangqi network for trusted v3 runs."""

	def __init__(
		self,
		in_channels: int = V3_INPUT_CHANNELS,
		channels: int = 64,
		num_blocks: int = 3,
		policy_channels: int = 16,
		policy_hidden: int = 256,
	) -> None:
		super().__init__()
		self.model_config = {
			"in_channels": in_channels,
			"channels": channels,
			"num_blocks": num_blocks,
			"policy_channels": policy_channels,
			"policy_hidden": policy_hidden,
		}
		self.stem = nn.Conv2d(in_channels, channels, kernel_size=3, padding=1)
		self.blocks = nn.ModuleList([ResidualBlock(channels) for _ in range(num_blocks)])
		self.p_conv = nn.Conv2d(channels, policy_channels, kernel_size=1)
		self.p_fc1 = nn.Linear(policy_channels * C.RANKS * C.FILES, policy_hidden)
		self.p_fc2 = nn.Linear(policy_hidden, C.NUM_SQUARES * C.NUM_SQUARES)
		self.v_conv = nn.Conv2d(channels, 16, kernel_size=1)
		self.v_fc1 = nn.Linear(16 * C.RANKS * C.FILES, 128)
		self.v_fc2 = nn.Linear(128, 1)

	def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
		x = F.relu(self.stem(x))
		for block in self.blocks:
			x = block(x)
		policy = F.relu(self.p_conv(x)).reshape(x.size(0), -1)
		policy = F.relu(self.p_fc1(policy))
		policy = self.p_fc2(policy)
		value = F.relu(self.v_conv(x)).reshape(x.size(0), -1)
		value = F.relu(self.v_fc1(value))
		value = torch.tanh(self.v_fc2(value))
		return policy, value.squeeze(-1)


class XQNetV4(XQNetV3):
	"""Progress-aware compact network; topology is migration-compatible with v3."""

	def __init__(
		self,
		in_channels: int = V4_INPUT_CHANNELS,
		channels: int = 64,
		num_blocks: int = 3,
		policy_channels: int = 16,
		policy_hidden: int = 256,
	) -> None:
		super().__init__(in_channels, channels, num_blocks, policy_channels, policy_hidden)


class ResidualBlock(nn.Module):
	def __init__(self, channels: int) -> None:
		super().__init__()
		self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
		self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		res = x
		x = F.relu(self.conv1(x))
		x = self.conv2(x)
		x = F.relu(x + res)
		return x


@torch.no_grad()
def infer_policy_value(model: XQNet, states: List) -> Tuple[List[List[float]], List[float]]:
	model.eval()
	device = next(model.parameters()).device
	inputs = torch.stack([state_to_tensor(s) for s in states]).to(device)
	logits, values = model(inputs)
	policies: List[List[float]] = []
	for i in range(logits.size(0)):
		p = torch.softmax(logits[i], dim=-1).detach().cpu().tolist()
		policies.append(p)
	vals = values.detach().cpu().tolist()
	return policies, vals


