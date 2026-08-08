#!/usr/bin/env python3
"""
Generic training script using the new AlphaZero framework.
Supports training for any game that implements GameInterface.
"""

import argparse
import json
import os
import sys
from typing import List, Dict

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import numpy as np

from alphazero import Trainer, TrainerConfig, AlphaZeroDataset, create_xiangqi_net
from xq.game_adapter import XiangqiGame


def load_jsonl(path: str) -> List[Dict]:
	"""Load self-play records from JSONL file."""
	records = []
	with open(path, 'r', encoding='utf-8') as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			game = json.loads(line)
			records.extend(game.get('records', []))
	return records


def records_to_samples(records: List[Dict], game: XiangqiGame):
	"""Convert sparse project JSONL records into Trainer sample tuples."""
	samples = []
	expected_shape = game.get_observation_shape()
	action_size = game.get_action_size()
	for index, record in enumerate(records):
		state = np.asarray(record["planes"], dtype=np.float32)
		if state.shape == (expected_shape[0], expected_shape[1] * expected_shape[2]):
			state = state.reshape(expected_shape)
		if state.shape != expected_shape:
			raise ValueError(
				f"record {index} has observation shape {state.shape}, expected {expected_shape}"
			)

		policy = np.zeros(action_size, dtype=np.float32)
		for action, probability in record.get("pi", {}).items():
			action_index = int(action)
			if not 0 <= action_index < action_size:
				raise ValueError(f"record {index} contains action {action_index} outside policy range")
			policy[action_index] = float(probability)
		total = float(policy.sum())
		if total > 0:
			policy /= total
		samples.append((state, policy, float(record["z"])))
	return samples


def main():
	parser = argparse.ArgumentParser(description="Train with generic AlphaZero framework")
	parser.add_argument("--game", default="xiangqi", choices=["xiangqi"], 
	                    help="Game to train (currently only xiangqi)")
	parser.add_argument("--data", required=True, help="Path to selfplay JSONL")
	parser.add_argument("--model_out", default="models/generic_latest.pt", help="Output model path")
	parser.add_argument("--epochs", type=int, default=10)
	parser.add_argument("--batch_size", type=int, default=32)
	parser.add_argument("--lr", type=float, default=1e-3)
	parser.add_argument("--resume", type=str, default=None, help="Resume from checkpoint")
	parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:<index>")
	args = parser.parse_args()

	from xq.device import resolve_torch_device
	device = resolve_torch_device(args.device)
	print(f"Using device: {device}")
	print(f"Training game: {args.game}")

	# Initialize game
	if args.game == "xiangqi":
		game = XiangqiGame()
		model = create_xiangqi_net().to(device)
	else:
		raise ValueError(f"Unknown game: {args.game}")

	# Load data
	records = load_jsonl(args.data)
	print(f"Loaded {len(records)} training samples")
	if not records:
		print("No data to train on!")
		return

	samples = records_to_samples(records, game)

	# Create trainer
	config = TrainerConfig(
		lr=args.lr,
		batch_size=args.batch_size,
		epochs=args.epochs,
		weight_decay=1e-4,
	)
	trainer = Trainer(model, config, device=device)

	# Resume from checkpoint if specified
	if args.resume and os.path.exists(args.resume):
		print(f"Resuming from {args.resume}")
		trainer.load(args.resume)

	print(f"Starting training for {args.epochs} epochs...")
	avg_loss = trainer.train_step(samples)
	print(f"Average combined loss: {avg_loss:.4f}")

	# Save model
	os.makedirs(os.path.dirname(args.model_out) or ".", exist_ok=True)
	trainer.save(args.model_out)
	print(f"Model saved to {args.model_out}")


if __name__ == "__main__":
	main()

