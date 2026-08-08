## Why

The current search and learning pipeline can execute portions of an AlphaZero-style workflow, but both MCTS implementations mishandle player-relative values and the advertised generic self-play/training commands no longer match their framework APIs. As a result, winning moves can be rejected, generated labels can be incorrect, and iterative training does not reliably feed the learned network back into self-play.

## What Changes

- Correct player-perspective value selection and backup in both MCTS implementations.
- Evaluate terminal positions exactly and restrict Dirichlet exploration noise to the root.
- Make generic self-play and training scripts conform to the current game, MCTS, dataset, and trainer interfaces.
- Preserve absolute game outcomes while assigning per-position value targets from the recorded player's perspective.
- Turn the legacy API training loop into a minimal iterative AlphaZero loop: bootstrap if necessary, use the current champion for later self-play, train from a bounded replay window, evaluate a candidate against the champion, and promote only when it meets a configured score threshold.
- Add focused regression and pipeline tests for search direction, root noise, result labeling, replay selection, and model promotion decisions.

## Capabilities

### New Capabilities

- `correct-mcts-search`: Player-relative PUCT search with exact terminal evaluation, correct backup signs, root-only exploration noise, and visit-count temperature handling.
- `generic-training-pipeline`: Executable generic Xiangqi self-play and policy-value training commands with a consistent JSONL data contract.
- `iterative-alphazero-training`: A bounded replay and candidate-versus-champion training cycle that feeds accepted networks back into self-play.

### Modified Capabilities

None. This repository does not yet contain baseline OpenSpec capability specifications.

## Impact

- Search code: `xq/mcts.py`, `alphazero/mcts_generic.py`.
- Generic commands and training utilities: `scripts/self_play_generic.py`, `scripts/train_generic.py`, `alphazero/trainer.py`.
- Iterative training and API configuration: `xq/train_loop.py`, `api/server.py`.
- Tests and documentation will gain algorithm-focused coverage and updated usage expectations.
- Existing model tensor shapes and the sparse JSONL policy format remain compatible.
