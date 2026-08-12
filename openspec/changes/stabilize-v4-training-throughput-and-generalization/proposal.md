## Why

The v4 loop is using CUDA correctly, but synchronous Python search feeds the GPU with small intermittent batches while serial Arena evaluation consumes about 41% of each iteration. More importantly, the current learner strongly overfits its replay window, treats move-limit truncation as a certain draw, and promotes candidates using a statistically weak ten-game gate, so additional iterations do not reliably translate into stronger play.

## What Changes

- Replace thread-bound self-play scheduling with process-based CPU actors feeding one CUDA-owning batched inference service, while preserving a safe single-process fallback.
- Vectorize legal-action policy post-processing and expose queue, batch-size, throughput, and timing metrics.
- Preserve optimizer and scheduler state across iterations; add game-level validation, early stopping signals, gradient clipping, and separate policy/value metrics.
- Make replay game-aware and cause-aware, down-weight truncated-game value targets, sample outcome categories without repeatedly duplicating a small decisive set, and apply exact left-right Xiangqi augmentation.
- Train policy loss only across the legal actions represented by each search target and replace per-sample dense 8,100-element targets with sparse action/probability tensors.
- Replace the noisy serial ten-game Arena gate with reproducible paired-opening evaluation, no evaluation-time root noise, parallel games, periodic candidate evaluation, and sequential promotion decisions.
- Persist run manifests, candidate identities, per-game Arena evidence, and rejected candidate snapshots so training decisions remain auditable after restarts.
- Keep existing v4 model checkpoints and legacy JSONL replay readable; new replay metadata and optimizer state are additive.

## Capabilities

### New Capabilities

- `process-batched-selfplay`: Multi-process Xiangqi actors use a single bounded batched neural inference service with observable throughput and safe cancellation.
- `validated-v4-learning`: The v4 learner uses persistent optimization state, game-separated validation, legal-action policy loss, truncation-aware value weighting, and exact augmentation.
- `game-aware-replay`: Replay retains game provenance and terminal cause, supports stratified game-first sampling, and uses compact pre-tensorized training batches while remaining backward compatible.
- `reproducible-arena-gating`: Candidate evaluation uses deterministic paired openings, noise-free search, parallel execution, sequential evidence thresholds, and auditable model identities.

### Modified Capabilities

<!-- No synchronized main specifications currently exist; this change introduces the v4.1 contracts as new capabilities. -->

## Impact

- Primary code: `xq/selfplay.py`, `xq/evaluator.py`, `xq/train_loop.py`, `xq/mcts.py`, `scripts/arena.py`, model checkpoint helpers, API configuration, and training UI status rendering.
- Data: new optional replay metadata and compact tensor cache/shards; existing v4 JSONL records continue to load.
- Checkpoints: v4 network weights remain compatible; optimizer/scheduler state is stored separately or as optional checkpoint fields.
- Runtime: Windows process spawning and worker lifecycle become part of the training path; CUDA remains owned by exactly one inference process/service.
- Tests and documentation expand to cover deterministic symmetry transforms, replay stratification, masked loss, cancellation, worker failure, Arena pairing, and restart recovery.
