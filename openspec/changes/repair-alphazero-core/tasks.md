## 1. MCTS Correctness

- [x] 1.1 Fix Xiangqi MCTS terminal evaluation and side-to-move backup signs.
- [x] 1.2 Refactor generic MCTS to select child values from the parent perspective and update terminal-node statistics.
- [x] 1.3 Limit generic Dirichlet noise to explicit root expansion and add visit-count temperature output.
- [x] 1.4 Add deterministic regression tests for immediate wins, terminal policy bypass, root-only noise, and zero temperature.

## 2. Generic Data Pipeline

- [x] 2.1 Update generic self-play to use the current MCTS API and NumPy observation contract.
- [x] 2.2 Correct absolute game results and per-player value target assignment.
- [x] 2.3 Convert sparse JSONL records into dense NumPy samples accepted by the generic trainer.
- [x] 2.4 Update the generic training command and trainer loss path to use the current configuration and method signatures.
- [x] 2.5 Add tests for both supported plane layouts, sparse policies, and win/draw labeling.

## 3. Iterative Training Loop

- [x] 3.1 Add bounded recent-file replay loading with newest-sample truncation.
- [x] 3.2 Make neural self-play the default after bootstrap and fail visibly on incompatible champion checkpoints.
- [x] 3.3 Train candidates separately from champions and implement configurable arena promotion.
- [x] 3.4 Expose replay, arena, and promotion settings through the training API and status response.
- [x] 3.5 Add tests for replay limits, bootstrap promotion, acceptance, rejection, and failure status.

## 4. Verification and Documentation

- [x] 4.1 Run dependency-free unit tests and Python compilation checks.
- [x] 4.2 Run tensor pipeline and integration tests when PyTorch and NumPy are available, otherwise record the dependency limitation.
- [x] 4.3 Update usage documentation to identify the canonical working commands and iterative training behavior.
- [x] 4.4 Validate the completed OpenSpec change and reconcile every task checkbox with the implementation.
