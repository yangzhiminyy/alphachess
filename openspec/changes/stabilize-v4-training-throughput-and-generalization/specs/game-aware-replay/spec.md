## ADDED Requirements

### Requirement: Replay retains game provenance
Replay loading SHALL preserve a stable game ID, source identity, terminal result/cause, ply, game length, network version, and per-position search target for every selected sample.

#### Scenario: New replay game
- **WHEN** a newly generated game is appended
- **THEN** its records SHALL be recoverable as one game with explicit terminal cause and stable identity

#### Scenario: Legacy replay game
- **WHEN** an existing v4 JSONL game lacks the new metadata
- **THEN** the loader SHALL derive deterministic provenance and SHALL continue to load valid planes, policy, and values

### Requirement: Cause-aware game-first sampling
The replay sampler SHALL select games by configurable outcome/cause strata before selecting a bounded number of positions from each game and SHALL report raw and sampled distributions.

#### Scenario: Sufficient samples in a stratum
- **WHEN** a requested stratum contains enough distinct games and positions
- **THEN** the sampler SHALL avoid replacement and SHALL cap the contribution of any one game

#### Scenario: Sparse stratum
- **WHEN** a requested stratum cannot satisfy its allocation
- **THEN** unused capacity SHALL be redistributed deterministically to available strata without silently duplicating a small set

### Requirement: Truncation-aware value weights
Replay preparation SHALL distinguish confirmed terminal results from move-limit, stopped, ongoing, or unknown outcomes and SHALL attach a configurable value-loss weight.

#### Scenario: Move-limit game
- **WHEN** a game ends because the configured move limit is reached
- **THEN** its policy targets SHALL remain eligible and its value target SHALL receive the configured low truncation weight rather than full draw weight

#### Scenario: Interrupted game
- **WHEN** a game is stopped before a completed terminal or move-limit outcome
- **THEN** the game SHALL not be included as completed replay

### Requirement: Prepare compact tensors once
The learner SHALL convert selected planes and sparse policy data into reusable contiguous tensors once per replay preparation, not once per sample access and epoch.

#### Scenario: Multiple epochs or passes
- **WHEN** the same prepared sample is accessed more than once
- **THEN** the loader SHALL reuse its prepared tensors without reconstructing nested-list planes or a dense policy vector

