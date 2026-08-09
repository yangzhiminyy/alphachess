## 1. Self-Play Correctness and Diversity

- [x] 1.1 Separate raw visit policy targets from single-application temperature sampling and add deterministic regression tests.
- [x] 1.2 Expose the self-play temperature schedule through loop config, API, UI, and CLI entry points.
- [x] 1.3 Correct no-legal-move adjudication and persist explicit terminal/draw causes with rule tests.
- [x] 1.4 Add the 18-plane v3 history/repetition encoder and prove legacy/direct encoding equivalence where applicable.

## 2. Search and Encoding Hot Paths

- [x] 2.1 Replace scalar tensor construction with direct row-major tensor conversion and add a benchmark smoke check.
- [x] 2.2 Refactor MCTS expansion to generate legal moves once, retain concrete moves, and normalize only sparse legal priors.
- [x] 2.3 Reuse the selected child tree between self-play moves while applying fresh root noise exactly once.
- [x] 2.4 Add a reusable neural evaluator contract using inference mode, one model load, and observation-aware caching boundaries.

## 3. Versioned V3 Network and Data

- [x] 3.1 Implement the compact `XQNetV3` policy-value network and versioned checkpoint save/load helpers.
- [x] 3.2 Update self-play, Arena, API model loading, and model inspection to support both wrapped v3 and raw legacy checkpoints.
- [x] 3.3 Version v3 replay games and reject incompatible observation/network records before candidate optimization.

## 4. Batched Inference and Concurrent Games

- [x] 4.1 Implement a bounded queued evaluator that batches requests by size/deadline and records batching telemetry.
- [x] 4.2 Run configurable concurrent self-play workers through one shared evaluator without duplicate GPU models.
- [x] 4.3 Append and flush each completed game immediately with stable game IDs and valid crash-recovery behavior.

## 5. Training Lifecycle and Observability

- [x] 5.1 Add network version, worker, inference batch, wait, exploration, and warm-up settings to loop/API/UI configuration.
- [x] 5.2 Persist checkpoint generation and implement generation-based warm-up promotion before the Arena gate.
- [x] 5.3 Report phase, current batch progress, draw causes, phase durations, throughput, and evaluator metrics in status.
- [x] 5.4 Make fresh v3 paths the documented trusted-run defaults while retaining an explicit legacy rollback configuration.

## 6. Verification and Documentation

- [x] 6.1 Add unit tests for temperature entropy, history observations, sparse priors, batching, checkpoint compatibility, replay validation, and promotion persistence.
- [x] 6.2 Run the complete unit/integration suite, compilation checks, dependency checks, and OpenSpec validation.
- [x] 6.3 Run CUDA batch-one versus batched smoke benchmarks and a short concurrent v3 self-play without writing trusted replay.
- [x] 6.4 Document v3 migration, expected incompatibilities, recovery behavior, tuning guidance, and measured benchmark results.
- [x] 6.5 Reconcile all OpenSpec tasks and leave the completed change ready for review and archive.
