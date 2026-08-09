## Why

Neural self-play currently needs roughly 45 minutes for ten games while the P106-100 remains only 25-40% utilized, and 45 of the first 50 neural games ended as draws. Profiling shows that Python tensor construction, repeated legal-move generation, single-position GPU synchronization, and an accidentally double-applied sampling temperature prevent the training loop from producing diverse data efficiently.

## What Changes

- Apply self-play temperature exactly once, keep the training policy target separate from the move-sampling distribution, and expose the exploration schedule through the training API and UI.
- Correct Xiangqi no-legal-move adjudication and make neural observations repetition-aware so the model can distinguish identical boards with different histories.
- Replace per-square tensor writes and duplicate legal-move generation with reusable encoded observations and legal action lists.
- Add a shared batched neural evaluator and concurrent game workers so one GPU model evaluates several MCTS leaves per forward pass.
- Reuse neural evaluators and search work where safe, transfer only legal-action priors, and persist each completed self-play game immediately.
- Introduce a compact, explicitly versioned `v3` Xiangqi network/checkpoint format with a substantially smaller policy head while retaining read support for legacy checkpoints.
- Add persistent generation metadata, staged bootstrap promotion, phase timing, draw-cause, throughput, batch-size, and GPU-facing status metrics.
- **BREAKING**: trusted `v3` training uses new observation planes and a new checkpoint wrapper; pre-v3 replay data and raw legacy checkpoints cannot be mixed into a `v3` run.

## Capabilities

### New Capabilities

- `diverse-selfplay-policy`: Single-application temperature, history-aware observations, rule-correct outcomes, and measurable self-play diversity.
- `batched-neural-search`: Efficient state/legal-action processing, shared batched CUDA inference, concurrent games, and safe search reuse.
- `versioned-xiangqi-training`: Versioned v3 networks and checkpoints, compatible legacy loading, staged promotion, incremental persistence, and training telemetry.

### Modified Capabilities

None. The repository has no synchronized main capability specs; the completed core and CUDA changes remain intact and this change adds the deferred performance and architecture requirements.

## Impact

- Search and state code: `xq/mcts.py`, `xq/state.py`, `xq/policy.py`.
- Neural inference and checkpoint code: `xq/nn.py` plus new evaluator/model I/O modules.
- Self-play and orchestration: `xq/selfplay.py`, `xq/train_loop.py`, `scripts/arena.py`.
- API and UI configuration/status: `api/server.py`, `web/train.js`.
- Replay/checkpoint compatibility: new v3 data/model directories are required; legacy inspection and explicit legacy runs remain supported.
- Tests, profiling smoke checks, and training documentation are expanded.
