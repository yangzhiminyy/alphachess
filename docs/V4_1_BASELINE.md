# v4.1 training baseline

Recorded on 2026-08-12 before implementing the OpenSpec change
`stabilize-v4-training-throughput-and-generalization`.

## Frozen run

- Training was stopped cleanly during iteration 38 self-play.
- Champion generation: 17.
- Champion path: `models/v4/latest.pt`.
- Champion SHA-256: `62A3865AF216AC29978ECDC95087F1A36C0EBD913E13FDD57341DDBA44460B60`.
- The stop request arrived after 1/10 games; incomplete games were not appended.
- Existing `models/v4`, `models/v4/generations`, and `data/v4` are read-only migration inputs for v4.1 experiments. New smoke and production runs use separate `models/v4_1` and `data/selfplay_v4_1` paths.

## Last completed iteration measurements

| Metric | Baseline |
| --- | ---: |
| Self-play wall time | 593.70 s |
| Self-play throughput | 1.62 positions/s |
| Training wall time | 55.44 s |
| Arena wall time | 340.52 s |
| Arena result | 0 win / 8 draw / 2 loss, score 0.40 |
| Self-play workers | 8 threads |
| Inference batch limit | 8 |
| MCTS simulations | 100 per move |
| Arena simulations | 50 per move |

The preceding iteration measured 1.96 positions/s with evaluator average batch 4.04, which is the comparison point for actor/batch benchmarks.

## Data and quality baseline

- 370 completed games were available at the audit point.
- 65.9% were draws: 38.1% repetition draws and 27.8% move-limit draws.
- The newest 20 replay files contained 22,234 positions, of which 23.6% came from decisive games.
- Generation 17 achieved 98.2%–99.4% decisive-value sign accuracy on replay iterations 29–34 but only 50.0%–52.3% on held-out iterations 35–36.
- The 33 completed Arena gates contained 330 games with a 70.9% draw rate. Fourteen candidates were promoted; seven promotions landed exactly on the 0.55 threshold.

## Compatibility constraints

- Do not change v4 observation shape `(20, 10, 9)` or the external 8,100 action IDs in this change.
- Existing wrapped v4 checkpoints and JSONL replay must remain readable.
- Child actor processes must not initialize CUDA; one parent-owned evaluator is the CUDA authority.
- Xiangqi legality, repetition, long-check, and chase rules are not rewritten as part of v4.1.
- A v4.1 smoke run must not overwrite the frozen v4 model or data directories.

## Baseline test status

The standard-library suite collected 62 tests. Before v4.1 implementation, 61 passed and one pre-existing test failed because a v3 test inherited the now-v4 default model path and therefore loaded `models/v4/latest.pt` before reaching its mocked failure. The v4.1 integration work must make the suite fully isolated and green.
