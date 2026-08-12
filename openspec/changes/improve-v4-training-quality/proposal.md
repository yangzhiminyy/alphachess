## Why

The completed v3 run proved that the CUDA pipeline and search are stable, but 718 of 1,000 games were draws and 78.9% of training positions had a zero value target. The final champion reached generation 23 yet converted only 3 of 10 games against a random opponent, so continuing the same replay mix would reinforce drawish play rather than improve endgame conversion.

## What Changes

- Introduce a v4 observation and checkpoint boundary with normalized game-progress and no-capture-progress planes, while retaining explicit v3 and legacy loading.
- Bootstrap a fresh v4 champion from the trusted v3 champion by widening only the input stem and retaining compatible learned weights.
- Balance replay sampling by outcome so long drawn games cannot dominate candidate optimization; expose the target decisive-position fraction.
- Persist every promoted generation and every Arena decision instead of retaining only `latest.pt` and the most recent rejected candidate.
- Increase the default Arena sample from 4 to 10 color-balanced games and retain the last Arena result in training status.
- Use fresh `data/v4` and `models/v4` defaults without modifying the completed v3 run.

## Capabilities

### New Capabilities

- `balanced-v4-replay`: Outcome-aware replay sampling, v4 data validation, and observable sampled class balance.
- `progress-aware-v4-network`: Twenty-plane v4 observations, versioned model support, and compatible initialization from a v3 checkpoint.
- `auditable-training-lifecycle`: Persistent generation snapshots, durable Arena history, stronger evaluation defaults, and retained status results.

### Modified Capabilities

None. The repository currently has no synchronized main specifications; this change defines new v4 contracts and leaves v3 behavior explicitly selectable.

## Impact

The change affects observation encoding, checkpoint loading/migration, replay loading and DataLoader sampling, the iterative training loop, Arena metadata, API request/status models, Web training defaults, tests, and training documentation. V4 models and replay are intentionally incompatible with v3 input shapes, but the v3 champion remains loadable as a migration source and as an evaluation baseline.
