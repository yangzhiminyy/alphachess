# Corrected AlphaZero Core Workflow

This document describes the canonical local workflow after the `repair-alphazero-core` change.

## Value Convention

All policy-value functions, terminal adapters, and MCTS nodes use the value from the current side-to-move perspective. Moving from a child state to its parent negates the value exactly once. Dirichlet noise is used only at a self-play search root.

## Generic One-Shot Workflow

Generate data:

```bash
python scripts/self_play_generic.py --games 10 --sims 100 --out data/new/selfplay.jsonl
```

Train a generic BatchNorm model:

```bash
python scripts/train_generic.py --data data/new/selfplay.jsonl --model_out models/generic_latest.pt --epochs 10
```

Continue self-play with that model:

```bash
python scripts/self_play_generic.py --games 10 --sims 100 --model models/generic_latest.pt --out data/new/selfplay_002.jsonl
```

The generic trainer accepts both `15 x 90` legacy planes and native `15 x 10 x 9` planes. Policies remain sparse in JSONL and are expanded to 8,100 entries during training.

## Iterative API Workflow

Fresh `/api/train/start` runs use the versioned `XQNetV3` pipeline by default:

- checkpoint: `models/v3/latest.pt`;
- replay: `data/v3`;
- observation: 18 planes (15 board/side planes, repetition count, previous-move source, previous-move destination);
- one shared CUDA model serving queued inference requests from concurrent self-play games.

The previous pipeline remains available by explicitly setting `network_version: "legacy"`, a legacy model path, and a separate legacy data directory. Never point a v3 run at legacy replay data: the loader rejects missing or incompatible version metadata before optimization.

Each successful iteration now performs:

1. Self-play with the current champion network; if no champion exists, bootstrap with baseline MCTS. Completed games are appended and flushed immediately.
2. Load a bounded window of recent JSONL files and newest samples.
3. Initialize a candidate from the champion and train it without overwriting the champion.
4. Play a color-balanced candidate-versus-champion arena.
5. Promote the candidate only if its score reaches `promotion_threshold`.

Important configuration fields:

- `use_nn`: defaults to `true`; use the champion after bootstrap.
- `network_version`: `v3` for new trusted runs, or `legacy` for an explicit rollback.
- `selfplay_workers`: concurrent games feeding the shared evaluator; start with `8`.
- `inference_batch_size`: maximum GPU inference batch; start with `8` on a 6 GB P106-100.
- `inference_wait_ms`: maximum request aggregation delay; start with `2.0` ms.
- `tau_moves`, `tau_start`, `tau_final`: move-sampling exploration schedule. Temperature is applied once; raw visit counts remain the policy target.
- `replay_window_files`: maximum recent replay files to load.
- `replay_max_samples`: maximum newest positions used for training.
- `arena_games`: evaluation games; set to `0` to promote every trained candidate.
- `arena_sims`: MCTS simulations per evaluation move.
- `promotion_threshold`: candidate score required for promotion.
- `warmup_generations`: number of initial v3 generations promoted without an Arena gate; defaults to `3`.

The training status also reports phase, generation, current batch progress, result/draw causes, phase durations, positions per second, and evaluator batch metrics.

## Data Compatibility Warning

Self-play data generated before the MCTS perspective and temperature fixes can contain inverted or nearly one-hot search targets. It also lacks the v3 history planes. Keep it outside `data/v3`. Raw legacy checkpoints remain loadable only under `network_version: "legacy"`; they are not silently converted into v3 champions.

If the process or computer stops unexpectedly, already completed games remain as complete JSONL lines. Restart with the same v3 paths to reuse those records. A candidate checkpoint never overwrites the champion until promotion uses an atomic replace.

## Verification

Dependency-free algorithm tests:

```bash
python -m unittest discover -s tests -v
```

Tensor and full integration tests additionally require the versions of NumPy and PyTorch listed by the project environment.
