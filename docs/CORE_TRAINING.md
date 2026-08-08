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

The `/api/train/start` loop uses the legacy `XQNet` checkpoint format for compatibility with `models/latest.pt`.

Each successful iteration now performs:

1. Self-play with the current champion network; if no champion exists, bootstrap with baseline MCTS.
2. Load a bounded window of recent JSONL files and newest samples.
3. Initialize a candidate from the champion and train it without overwriting the champion.
4. Play a color-balanced candidate-versus-champion arena.
5. Promote the candidate only if its score reaches `promotion_threshold`.

Important configuration fields:

- `use_nn`: defaults to `true`; use the champion after bootstrap.
- `replay_window_files`: maximum recent replay files to load.
- `replay_max_samples`: maximum newest positions used for training.
- `arena_games`: evaluation games; set to `0` to promote every trained candidate.
- `arena_sims`: MCTS simulations per evaluation move.
- `promotion_threshold`: candidate score required for promotion.

The training status includes `candidate_model`, `replay_samples`, `candidate_score`, `promoted`, and `error`.

## Data Compatibility Warning

Self-play data generated before the MCTS perspective fix can contain inverted search targets. Use a new data directory, such as `data/new`, when establishing a trusted training run. Existing checkpoints can still be loaded as a starting champion, but their strength should be re-evaluated.

## Verification

Dependency-free algorithm tests:

```bash
python -m unittest discover -s tests -v
```

Tensor and full integration tests additionally require the versions of NumPy and PyTorch listed by the project environment.
