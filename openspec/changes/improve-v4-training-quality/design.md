## Context

The v3 run completed 100 iterations, 1,000 games, and 101,526 positions without runtime failure. Its final champion was generation 23, but 71.8% of games were draws and 78.9% of position targets were `z=0`. Repetition draws fell late in training while move-limit draws rose, showing that the network learned to avoid some short cycles but could not observe or reliably convert long-game progress. Only `latest.pt` and one rejected candidate were retained, so earlier promoted generations cannot be independently compared.

V4 must preserve the trusted v3 result, run on the same Windows/P106 environment, and remain compatible with the existing queued evaluator and 8,100-action policy contract.

## Goals / Non-Goals

**Goals:**

- Reduce the dominance of zero-value replay targets without discarding draw information.
- Make game progress and consecutive no-capture progress observable to the network.
- Start v4 from the learned v3 policy/value function rather than random weights.
- Make promotion decisions reproducible and later generations independently evaluable.
- Keep v3 and legacy models available for rollback and comparison.

**Non-Goals:**

- Implement Chinese-chess tablebases or a complete endgame curriculum in this change.
- Add reward shaping or change the zero-sum terminal value convention.
- Convert v3 replay records into fabricated v4 histories.
- Introduce multi-process actors or redesign the 8,100-action encoding.

## Decisions

### Add two fixed v4 progress planes

V4 uses the existing 18 planes plus normalized absolute ply and normalized consecutive no-capture ply. Both values are clipped to one using fixed v4 reference constants (150 total plies and 120 no-capture plies), making encoding deterministic and selected solely by `network_version`.

This is preferred over passing loop configuration into the encoder because checkpoints and interactive inference must reproduce the same observation without the original API request. It is preferred over merely reducing `max_moves`, which would relabel more positions as draws without teaching conversion.

### Widen v3 into v4 without changing initial predictions

`XQNetV4` keeps the compact v3 topology but accepts 20 channels. Migration copies every equal-shaped tensor, copies the 18 v3 stem channels into the v4 stem, and initializes the two new stem channels to zero. A migrated v4 checkpoint is saved as generation zero before the first v4 self-play batch.

With identical first 18 observations, the migrated model has numerically equivalent outputs to v3. Automatic migration is used only when no v4 champion exists and a configured bootstrap checkpoint exists; otherwise the existing baseline bootstrap remains available.

### Balance sampled positions, not stored replay

JSONL replay remains an auditable record of the games actually played. Before each training epoch, a deterministic sampler selects exactly the configured decisive-position fraction (default 0.5) with replacement from `z != 0` records and fills the remainder from `z == 0` records. If either class is absent, all samples come from the available class.

This is preferred over deleting draw games or modifying value labels. Replacement preserves the configured training length while preventing the smaller decisive pool from limiting the epoch. The status reports source-pool balance and the configured sampled balance.

### Persist promotion and Arena evidence

Before atomic promotion, the candidate is copied to `models/v4/generations/generation_NNNN.pt`; promotion then replaces `latest.pt`. Each Arena result is appended and flushed to `models/v4/arena_history.jsonl` with iteration, generations, score, wins/draws/losses, timing, and model paths. The default gate uses 10 color-balanced games.

Status retains the last candidate score and Arena result while a new self-play batch runs instead of clearing the evidence immediately. This is preferred over relying on transient console output.

### Keep v4 paths and versions isolated

Fresh defaults are `data/v4` and `models/v4/latest.pt`. V4 replay requires 20 planes and explicit v4 metadata. Legacy and v3 checkpoints remain loadable, but their replay cannot enter a v4 training window.

## Risks / Trade-offs

- **Oversampled decisive records can overfit** → Keep all source records, expose the ratio, and make the fraction configurable rather than hard-coded.
- **Fixed progress references differ from custom move limits** → Clip values and document that non-default move limits change semantics; revisit checkpoint-carried observation config only if experiments require it.
- **V3-to-v4 migration may accidentally change predictions** → Add an output-equivalence regression test before using automatic bootstrap.
- **Ten-game Arena increases iteration time** → Preserve configurability and record timings so the reliability/cost trade-off is measurable.
- **Generation snapshots consume disk** → Compact v4 checkpoints are about 11 MB, so 100 promoted generations remain modest relative to replay data.
- **Balanced labels do not teach checkmating technique by themselves** → Treat an endgame curriculum as a later change after measuring v4 conversion.

## Migration Plan

1. Freeze `models/v3/latest.pt` and `data/v3` as the v3 benchmark.
2. Land v4 encoding, model creation, and migration equivalence tests.
3. Land deterministic balanced sampling and sampled-balance telemetry.
4. Land generation snapshots, Arena history, API/UI configuration, and documentation.
5. Start with `models/v4/latest.pt`, `data/v4`, and `bootstrap_model_path=models/v3/latest.pt`.
6. Verify generation zero against v3 before allowing the first self-play batch.
7. Roll back by stopping v4 and selecting the unchanged v3 model/data paths with `network_version=v3`.

## Open Questions

None for this change. A future endgame curriculum should be based on fixed v4 evaluation results rather than added before the replay-balance effect is measured.
