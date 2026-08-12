## 1. Baseline and Configuration

- [x] 1.1 Record the stopped generation-17 baseline, current model hash, performance counters, and compatibility constraints in training documentation.
- [x] 1.2 Add validated v4.1 configuration fields for backend selection, optimizer/scheduler, validation, replay strata, truncation weight, augmentation, Arena interval, and sequential gate schedule.
- [x] 1.3 Extend status/API serialization with effective backend, learner state, split metrics, sampled replay distribution, and Arena decision metadata.

## 2. Replay and Sparse Training Data

- [x] 2.1 Introduce game-envelope replay loading with stable provenance and backward-compatible legacy metadata inference.
- [x] 2.2 Implement deterministic game-first, cause-aware stratified sampling with per-game position caps and redistribution without avoidable replacement.
- [x] 2.3 Prepare reusable plane tensors, sparse action/probability tensors, and terminal-cause value weights once per selected sample.
- [x] 2.4 Implement exact left-right plane/action augmentation and involution/legal-mapping tests.
- [x] 2.5 Add replay tests for legacy loading, interrupted-game exclusion, truncation weighting, strata reporting, and per-game caps.

## 3. Validated Persistent Learner

- [x] 3.1 Implement padded sparse policy collation and legal-support masked cross-entropy without dense 8,100-element targets.
- [x] 3.2 Add deterministic game-level train/validation splitting and separate train/validation policy, value, KL, and value-accuracy metrics.
- [x] 3.3 Persist and restore optimizer, warmup/cosine scheduler, global step, source champion identity, and learner configuration atomically.
- [x] 3.4 Add one-epoch defaults, `3e-4` learning rate, gradient clipping, early-stopping signals, and compatible legacy-checkpoint initialization.
- [x] 3.5 Add learner tests for illegal-logit masking, variable legal counts, split isolation, resume equivalence, and legacy checkpoint fallback.

## 4. Batched Inference and Process Self-Play

- [x] 4.1 Vectorize evaluator legal-action gather, masked softmax, and host transfer while retaining numerical equivalence tests.
- [x] 4.2 Add evaluator queue-wait, forward, post-processing, batch histogram, timeout, and liveness metrics.
- [x] 4.3 Implement top-level spawn-safe CPU actor and remote evaluator request/response protocol using bounded queues and compact payloads.
- [x] 4.4 Implement the parent coordinator with one CUDA-owning evaluator, request batching/routing, per-game seeds, and ordered result collection.
- [x] 4.5 Implement bounded stop, sentinel, timeout, actor-crash propagation, exact-child cleanup, and threaded fallback behavior.
- [x] 4.6 Add CPU process smoke tests plus stop/failure/no-partial-replay tests; add an opt-in CUDA process benchmark.

## 5. Reproducible Periodic Arena

- [x] 5.1 Add an explicit MCTS root-noise control and ensure self-play enables it while Arena/API deterministic play disables it.
- [x] 5.2 Add a versioned legal opening suite and color-swapped paired-game scheduling with deterministic seeds.
- [x] 5.3 Run Arena games concurrently through bounded workers and separate champion/candidate batched evaluators.
- [x] 5.4 Implement configurable cumulative sequential checkpoints, early accept/reject, final confidence-bound promotion, and test schedules.
- [x] 5.5 Persist a candidate across learner batches, run Arena at the configured interval, and retain uniquely named rejected candidates and evidence.
- [x] 5.6 Extend Arena history with checkpoint hashes, opening/color/seed/cause/plies, search configuration, timing, and restart-safe decision state.

## 6. Integration, Verification, and Documentation

- [x] 6.1 Update API, CLI, web controls, and documentation with safe defaults and a separate `models/v4_1` / `data/selfplay_v4_1` launch example.
- [x] 6.2 Run focused unit/integration tests, the complete test suite, and OpenSpec validation; resolve all regressions.
- [x] 6.3 Benchmark thread versus process actor matrices on CPU/CUDA and record positions/s, games/hour, batch distribution, phase timings, and GPU duty.
- [x] 6.4 Run a short isolated v4.1 smoke iteration, verify restart recovery and audit artifacts, then document the recommended next training command.
