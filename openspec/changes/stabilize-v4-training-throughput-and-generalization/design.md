## Context

The current v4 run demonstrates three coupled problems. Eight thread-based games generate only about 1.96 positions/s and produce an average neural batch of 4.04, because Python move generation and MCTS remain serialized by the GIL. The learner then repeatedly expands JSON records and dense 8,100-action targets, resets Adam every iteration, and fits three epochs over a highly overlapping 22k-position window. Finally, ten serial noisy Arena games consume roughly 41% of wall time while providing insufficient evidence in a 70% draw environment.

The implementation runs on Windows from a Uvicorn background training thread, uses a single NVIDIA P106-100, and must preserve generation 17 plus all existing v4 JSONL replay. Xiangqi repetition, long-check, and chase behavior are correctness-sensitive, so this change does not rewrite rule evaluation.

## Goals / Non-Goals

**Goals:**

- Feed one CUDA model from true multi-core self-play without allowing child processes to initialize CUDA.
- Make worker stop, crash, timeout, and restart behavior bounded and observable.
- Eliminate per-sample dense policy targets and train against the same legal-action support used at inference.
- Preserve optimization state and measure generalization on games excluded from training.
- Stop treating time/move-limit truncation as a certain draw value target.
- Make candidate promotion reproducible and statistically meaningful while amortizing Arena cost.
- Preserve old v4 checkpoints/replay and provide configuration fallbacks for constrained environments.

**Non-Goals:**

- Changing the v4 neural network tensor shapes or replacing the 8,100 action ID space.
- Reimplementing Xiangqi legality, repetition, long-check, or chase rules in native code.
- Introducing v5 history planes, WDL heads, compact move planes, endgame curriculum, or expert-game supervision.
- Deleting or rewriting existing model and replay directories.

## Decisions

### 1. Spawn CPU actors and retain one parent-owned CUDA evaluator

Self-play actors are top-level, spawn-safe Python process targets. Each actor owns a `GameState` and MCTS, sets Torch CPU thread counts to one, and communicates tensor-ready observations plus legal action IDs through bounded multiprocessing queues. A coordinator in the training process owns the only CUDA model, batches requests, and routes responses by actor/request ID. A process-shared stop event is checked before every search and queue operation.

This keeps CUDA out of forked/spawned workers, avoids one model copy per actor, and retains centralized batching. Threaded self-play remains a configured fallback for tests and environments where process startup fails. Merely increasing the existing thread count was rejected because move generation is predominantly Python code under the GIL.

### 2. Vectorize evaluator post-processing

The evaluator pads legal action IDs and validity masks for the full neural batch, gathers logits once, applies one masked softmax, and performs one host transfer. Batch latency, request count, queue wait, forward time, post-processing time, and batch-size histogram are reported. Host pinning/non-blocking transfer is enabled only when supported and benchmarked; it is not a correctness dependency.

### 3. Preserve games as the replay sampling unit

Replay loading first creates game envelopes containing a stable game ID, source file/line, terminal cause, result, length, and records. Legacy files receive deterministic derived IDs and inferred causes. The sampler selects games within decisive, repetition-draw, move-limit, and other strata, then caps/samples positions within each selected game. Sampling with replacement is avoided until a stratum is exhausted.

For this change, compactness is achieved by converting observation planes and sparse action/probability arrays once per selected sample, outside `Dataset.__getitem__`. A versioned disk shard/mmap format is deferred until measurements show that in-memory preparation is no longer sufficient.

### 4. Use sparse legal-action policy supervision

Each batch pads only its sparse MCTS action IDs/probabilities. Training gathers the corresponding logits, masks padding, computes log-softmax across the legal support, and applies cross-entropy against normalized visit probabilities. This matches inference behavior without changing external action IDs or checkpoint shapes.

Left-right augmentation flips the width dimension of every observation plane and remaps both source and destination squares. It is applied deterministically from the training RNG and covered by involution/legal-move tests. Rotation plus color swap is excluded because history semantics require separate validation.

### 5. Make value supervision terminal-cause aware

Checkmate, king capture, and rule-adjudicated decisive games use full value weight. Confirmed repetition draws retain draw targets. Move-limit and interrupted/unknown outcomes retain policy targets but receive a configurable value weight, defaulting to 0.05. The loader never treats an interrupted game as a completed training game.

### 6. Persist learner state and separate validation by game

The candidate checkpoint contains optional optimizer, scheduler, global-step, source-champion hash/generation, and configuration metadata. Atomic save/replace is used. Legacy weight-only checkpoints load with a fresh optimizer and explicit status metadata.

A deterministic hash of game ID assigns entire games to validation. Training defaults to one epoch, Adam at `3e-4`, 500-step warmup followed by cosine decay, and gradient clipping at 1.0. Policy loss, value loss, validation losses, masked KL, value sign accuracy, learning rate, and train/validation counts are recorded. Validation data is never used for an optimizer step.

### 7. Accumulate a persistent candidate and evaluate periodically

The learner trains a persistent candidate for a configurable number of data batches, default four, before Arena. Each intermediate batch atomically saves candidate weights and optimizer state. A rejected candidate is retained with its identity/evidence; the next candidate starts from the champion and fresh optimizer state. A promoted candidate atomically becomes the champion and receives a generation snapshot.

This was selected over evaluating every batch because current Arena cost dominates wall time and tiny candidate changes are hard to distinguish statistically.

### 8. Use paired openings and sequential Arena evidence

Arena uses a versioned deterministic opening suite. Every opening is played twice with colors swapped, `tau=0`, and root Dirichlet noise disabled. Games run through the same process-actor/central-evaluator pattern, with separate evaluator batches for champion and candidate.

Evidence is checked at cumulative 16, 32, and up to 96 games. Configurable early accept/reject thresholds are recorded together with a confidence bound; defaults are 0.65/0.35 at 16, 0.60/0.40 at 32, and final score at least 0.55 with a one-sided 95% lower bound above 0.50 at 96. Tests use small deterministic schedules. Each game records opening ID, colors, seed, result cause, plies, and both model hashes.

### 9. Keep configuration and rollout backward compatible

Existing API fields continue to work. New options have conservative defaults and expose the effective worker mode, device, and gate schedule. `device=cuda` is recommended for production so missing CUDA fails fast, but tests retain CPU/auto support. Existing replay and v4 weight files remain readable.

## Risks / Trade-offs

- [Windows spawn from an API-owned background thread can expose lifecycle bugs] → Keep all targets importable, bound every queue operation, add process smoke tests, and preserve a threaded fallback.
- [A dead actor can leave inference callers blocked] → Use request timeouts, parent liveness checks, a shared stop event, sentinel messages, and forced termination only for the exact child processes created by the coordinator.
- [Queue serialization can offset multiprocessing gains] → Send contiguous float32/float16 planes and compact integer legal IDs, bound payloads, and benchmark actor/batch combinations before raising defaults.
- [Sparse masked loss changes the scale of policy loss] → Record old/new metrics in tests and reset the scheduler when loading a legacy optimizer-less checkpoint.
- [Replay stratification can distort the natural game distribution] → Report both raw and sampled distributions and keep all fractions configurable.
- [Move-limit value down-weighting removes some useful draw information] → Preserve its policy targets and expose the weight for ablation; do not synthesize a winner from material.
- [Sequential thresholds can still be biased by a poor opening suite] → Version the suite, pair colors, publish per-opening outcomes, and periodically evaluate fixed external baselines.
- [The scope is broad] → Land in independently testable slices: learner correctness, evaluator batching, process actors, then Arena gating. Each slice retains a fallback path.

## Migration Plan

1. Freeze the stopped iteration-38 run and record generation-17 hashes and current configuration as the baseline.
2. Add replay metadata and the new loader while retaining legacy parsing; verify identical sample counts on existing files.
3. Add sparse prepared batches, validation, and optional optimizer state; run CPU tests against copied temporary checkpoints.
4. Add vectorized evaluator processing and compare outputs numerically with the existing evaluator.
5. Enable spawn actors behind `selfplay_backend=process`, validate on CPU, then CUDA, and keep `thread` as rollback.
6. Add periodic paired Arena behind explicit configuration; migrate the existing ten-game gate only after deterministic tests pass.
7. Run a short isolated `models/v4_1` and `data/selfplay_v4_1` smoke training before resuming long training. Existing `models/v4` and replay remain untouched.

Rollback is configuration-based: select the threaded backend, disable augmentation/validation gating additions, and load the last v4 weight-only champion. New metadata fields are ignored by old readers.

## Open Questions

- The optimal actor count and inference wait require a local matrix benchmark; start with six actors, batch eight, and 1 ms wait.
- The fixed opening suite should initially be generated from legal shallow prefixes and reviewed before it becomes a long-term rating anchor.
- Disk tensor shards remain deferred until replay preparation is measured after the in-memory conversion fix.
