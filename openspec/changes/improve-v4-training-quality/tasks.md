## 1. Progress-Aware V4 Network

- [x] 1.1 Add deterministic absolute-ply and no-capture-progress planes and expose the 20-plane v4 observation contract.
- [x] 1.2 Implement `XQNetV4` plus wrapped v4 checkpoint creation, loading, inspection, and device inference support.
- [x] 1.3 Implement non-destructive v3-to-v4 generation-zero migration with zero weights for new input channels.
- [x] 1.4 Add shape, history-difference, legacy/v3/v4 compatibility, and migration-output-equivalence tests.

## 2. Balanced Replay Optimization

- [x] 2.1 Validate v4 replay metadata and 20-plane record shapes before optimization.
- [x] 2.2 Implement deterministic outcome-balanced index sampling with exact configurable decisive/draw quotas and one-class fallback.
- [x] 2.3 Integrate balanced indices into every training epoch and report replay source/target balance in status.
- [x] 2.4 Add deterministic sampler, fallback, and end-to-end v4 dataset tests.

## 3. Auditable Training Lifecycle

- [x] 3.1 Persist every promoted v4 checkpoint under a generation-specific snapshot path before atomic champion replacement.
- [x] 3.2 Append and fsync structured Arena decisions, including iteration, generations, score, W/D/L, duration, and paths.
- [x] 3.3 Retain the last Arena result and promotion decision in status during later self-play phases.
- [x] 3.4 Change fresh v4 Arena defaults to 10 games while preserving explicit overrides and legacy behavior.
- [x] 3.5 Add snapshot, Arena-history recovery, retained-status, and promotion tests.

## 4. API, UI, CLI, and Migration Defaults

- [x] 4.1 Add v4, bootstrap path, replay-balance, snapshot, and Arena-history fields to loop and API configuration.
- [x] 4.2 Update Web training/model/Arena defaults and status panels for v4 paths and balance/Arena telemetry.
- [x] 4.3 Update self-play/CUDA/Arena model-loading entry points and model inspection for v4.
- [x] 4.4 Document v3 freeze, v4 bootstrap, incompatibilities, tuning, rollback, and independent evaluation workflow.

## 5. Verification

- [x] 5.1 Run focused v4 unit/integration tests and a generation-zero migration prediction comparison using the trained v3 champion.
- [x] 5.2 Run the full test suite, compilation, dependency checks, OpenSpec validation, and diff checks.
- [x] 5.3 Run a short CUDA v4 concurrent self-play/training smoke test outside trusted `data/v4` and record the result.
- [x] 5.4 Reconcile all OpenSpec tasks and leave the completed change ready for review without archiving it.
