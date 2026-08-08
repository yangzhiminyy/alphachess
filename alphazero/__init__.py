"""
AlphaZero framework: game-agnostic MCTS, neural network, and training.

Usage:
1. Implement GameInterface for your game
2. Create PolicyValueNet with appropriate NetworkConfig
3. Use GenericMCTS for self-play
4. Use Trainer for model updates
"""

from .game_interface import GameInterface
from .mcts_generic import GenericMCTS

__all__ = [
	"GameInterface",
	"PolicyValueNet",
	"NetworkConfig",
	"create_xiangqi_net",
	"GenericMCTS",
	"Trainer",
	"TrainerConfig",
	"AlphaZeroDataset",
]


def __getattr__(name):
	"""Load PyTorch-dependent components only when they are requested.

	This keeps the generic game and MCTS interfaces usable in lightweight
	environments (and in algorithm tests) without weakening errors for callers
	that actually request a neural-network component.
	"""
	if name in {"PolicyValueNet", "NetworkConfig", "create_xiangqi_net"}:
		from .network import PolicyValueNet, NetworkConfig, create_xiangqi_net
		return {
			"PolicyValueNet": PolicyValueNet,
			"NetworkConfig": NetworkConfig,
			"create_xiangqi_net": create_xiangqi_net,
		}[name]
	if name in {"Trainer", "TrainerConfig", "AlphaZeroDataset"}:
		from .trainer import Trainer, TrainerConfig, AlphaZeroDataset
		return {
			"Trainer": Trainer,
			"TrainerConfig": TrainerConfig,
			"AlphaZeroDataset": AlphaZeroDataset,
		}[name]
	raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

