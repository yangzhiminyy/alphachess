## Context

The API-controlled loop uses the legacy `XQNet`, a synchronous MCTS, and sequential games. A profile of 255 leaf expansions took 10.3 seconds: Python state encoding consumed 4.5 seconds, legal move generation consumed 3.9 seconds cumulatively, and network forward calls consumed 0.8 seconds. The current encoder takes about 28 ms per state versus 0.18 ms for an equivalent direct reshape. Pure CUDA throughput rises from roughly 106 positions/s at batch 1 to 1,500 positions/s at batch 8 on the installed P106-100, but the search always requests one position and immediately synchronizes.

The first trusted run also exposed a quality failure. Self-play applies temperature in both `MCTS.action_probs()` and `_select_with_temperature()`, making `tau=0.05` behave like an exponent of 400. After ply ten, every recorded move selected the policy argmax and 42 of 50 neural games reached threefold repetition, predominantly a four-ply cycle. The 15-plane observation contains only the current board and side to move, so the network cannot distinguish the first and second occurrence of the same position.

The completed core and CUDA changes intentionally excluded action encoding redesign, batched inference, multiprocessing, and full repetition rules. This change implements those deferred concerns while keeping explicit legacy read compatibility.

## Goals / Non-Goals

**Goals:**

- Correct sampling and Xiangqi terminal behavior before generating more trusted data.
- Preserve rich MCTS visit targets while using a configurable, single sampling temperature.
- Remove measured Python and duplicate legal-move hot spots.
- Batch neural evaluations from concurrent games through one device-resident model.
- Make repetition information observable to a compact v3 network.
- Persist enough checkpoint, replay, progress, and timing metadata to resume and diagnose local runs.
- Keep legacy raw state dictionaries loadable for explicit legacy play and inspection.

**Non-Goals:**

- Multi-host or multi-GPU actors.
- A perfect implementation of every tournament-specific long-check/long-chase ruling.
- Guaranteed bit-for-bit deterministic ordering when concurrent self-play is enabled.
- Automatic conversion of legacy replay positions into v3 history observations.
- Mixed precision optimization on Pascal hardware.

## Decisions

### Separate the policy target from the sampling policy

MCTS will expose the normalized root visit distribution without temperature as the training target. Self-play will derive a second distribution by applying the configured temperature exactly once and sample directly from it. The early exploration window defaults to 30 plies; the late temperature remains configurable instead of being hidden in `SelfPlayConfig`.

Storing raw visit targets was selected over storing the sharpened sampling distribution because it retains search information for policy training and makes exploration changes independent of the data contract.

### Generate legal moves once per expansion

An expansion will compute one legal move list, use it for terminal adjudication, create legal action indices, mask priors, and store the concrete `Move` on the node. `adjudicate_result()` will accept an optional precomputed list and will treat any no-legal-move position as a loss for the side to move, as required by Xiangqi.

The encoder will build a tensor from row-major planes directly instead of assigning 1,350 scalar tensor elements. Policy normalization will operate only on legal action logits/indices and return a sparse action-to-prior mapping.

### Introduce a shared evaluator contract

A neural evaluator owns model loading, observation encoding, device placement, inference mode, and legal-action softmax. A batched evaluator wraps it with a bounded request queue and one background GPU thread. Concurrent self-play workers submit encoded states and legal indices; the evaluator groups requests up to `inference_batch_size` or a short maximum wait.

Thread workers are chosen for the first local implementation because they integrate safely with the existing Windows Uvicorn process and share one CUDA model. Separate GPU models per process were rejected due to duplicated VRAM and lack of batching. The interface keeps the evaluator isolated so multiprocessing CPU actors can be added later without changing MCTS semantics.

### Reuse search work only within a game

After self-play selects an action, its child node becomes the next root and receives fresh root noise once. Network output caching may be scoped to the evaluator and keyed by the complete encoded observation. Cross-game tree sharing is excluded because repetition history changes terminal legality.

### Add an explicit v3 model and replay boundary

Legacy `XQNet` remains unchanged for old raw state dictionaries. `XQNetV3` uses 18 observation planes: the existing 15, a normalized current-position occurrence plane, and last-move from/to planes. Its dense 23.3M-parameter policy head is replaced by a low-rank head while preserving the external 8,100 action IDs.

V3 checkpoints are wrappers containing format version, network version, generation, model configuration, state dictionary, and optional training metadata. V3 replay games declare their observation/network version and contain 18-plane records. Training fails clearly rather than mixing 15-plane legacy replay into a v3 candidate.

This explicit break was selected over silently widening the legacy stem because silent conversion would make experiments impossible to audit and would preserve the oversized policy head.

### Stage promotion during bootstrap

Checkpoint generation persists across service restarts. For a configurable number of early v3 generations, a successfully trained candidate is promoted without Arena gating; after warm-up, the existing color-balanced threshold gate applies. This prevents a random first champion plus four draw-heavy games from permanently blocking learning while retaining protection later.

### Persist games and telemetry incrementally

Each completed game is appended and flushed immediately. Status reports phase, completed batch games, draw causes, positions/s, evaluator requests, average/maximum inference batch, phase durations, network version, and checkpoint generation. A crash can lose only in-flight games, not an entire completed batch.

## Risks / Trade-offs

- **Concurrent completion changes JSONL game order** → Treat games as an unordered replay set and assign stable per-game IDs.
- **Threaded workers still share the Python GIL for rules** → The first gain comes from GPU batching and CPU/GPU overlap; retain the evaluator boundary for later process actors.
- **Longer exploration can reduce immediate playing strength** → Apply it only to self-play sampling; Arena remains deterministic.
- **History planes invalidate old data/models** → Require new v3 paths and preserve explicit legacy loaders.
- **A smaller policy head can reduce capacity** → Keep the 8,100 action contract, cover load/shape behavior, and compare v3 against the legacy baseline through Arena.
- **Automatic early promotion can accept a regression** → Limit it to a small persisted generation count and retain every generation checkpoint metadata.
- **Wall-clock performance tests are noisy** → Test batching and call counts deterministically; report benchmarks without brittle timing assertions.

## Migration Plan

1. Land correctness fixes and regression tests without resuming v2 training.
2. Land encoder/legal-list optimizations and verify legacy inference equivalence.
3. Add versioned model I/O, `XQNetV3`, and v3 replay validation.
4. Add the shared/batched evaluator, concurrent game workers, incremental persistence, and telemetry.
5. Start a fresh run with `data/v3` and `models/v3/latest.pt`; keep v2 read-only for comparison.
6. Use staged promotion for the configured warm-up generations, then enable the Arena gate.
7. Roll back by selecting `network_version=legacy`, legacy paths, one worker, and batch size one.

## Open Questions

None. Multiprocessing actors and a move-plane policy encoding remain candidates for a later, profile-driven change.
