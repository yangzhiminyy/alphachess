import argparse
import os
import sys
from typing import List

# Add parent directory to path so we can import xq
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from xq.selfplay import SelfPlayConfig, iter_self_play_games, save_jsonl


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate self-play games using MCTS/MCTS+NN")
    parser.add_argument("--games", type=int, default=1)
    parser.add_argument("--engine", default="mcts", choices=["mcts", "mcts_nn"])
    parser.add_argument("--sims", type=int, default=100)
    parser.add_argument("--max_moves", type=int, default=150)
    parser.add_argument("--tau_moves", type=int, default=30)
    parser.add_argument("--tau_start", type=float, default=1.0)
    parser.add_argument("--tau_final", type=float, default=0.25)
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, or cuda:<index>")
    parser.add_argument("--network_version", choices=["legacy", "v3", "v4"], default="v4")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--inference_batch_size", type=int, default=8)
    parser.add_argument("--inference_wait_ms", type=float, default=2.0)
    parser.add_argument("--out", type=str, default="selfplay.jsonl")
    args = parser.parse_args()

    cfg = SelfPlayConfig(
        engine=args.engine,
        sims=args.sims,
        max_moves=args.max_moves,
        tau_moves=args.tau_moves,
        tau_start=args.tau_start,
        tau_final=args.tau_final,
        model_path=args.model_path,
        device=args.device,
        network_version=args.network_version,
    )

    # Create output directory if needed
    out_dir = os.path.dirname(args.out)
    if out_dir and not os.path.exists(out_dir):
        os.makedirs(out_dir, exist_ok=True)
    
    evaluator = None
    if args.engine == "mcts_nn":
        if not args.model_path:
            parser.error("--model_path is required for mcts_nn")
        from xq.device import resolve_torch_device
        from xq.evaluator import BatchedNeuralEvaluator

        evaluator = BatchedNeuralEvaluator.from_path(
            args.model_path,
            resolve_torch_device(args.device),
            expected_network_version=args.network_version,
            max_batch_size=args.inference_batch_size,
            max_wait_ms=args.inference_wait_ms,
        )

    games: List[dict] = []
    try:
        for i, game in enumerate(
            iter_self_play_games(cfg, args.games, policy_fn=evaluator, workers=args.workers),
            1,
        ):
            games.append(game)
            print(
                f"Game {i}/{args.games}: result={game['result']}, "
                f"cause={game['result_cause']}, positions={len(game['records'])}"
            )
    finally:
        if evaluator is not None:
            print(f"Evaluator metrics: {evaluator.snapshot_metrics()}")
            evaluator.close()

    save_jsonl(args.out, games)
    print(f"Saved {len(games)} games to {args.out}")


if __name__ == "__main__":
    main()


