## ADDED Requirements

### Requirement: V4 observes game and no-capture progress
The v4 observation SHALL contain the v3 18 planes plus a normalized absolute-ply plane and a normalized consecutive-no-capture-ply plane.

#### Scenario: Same board at different progress
- **WHEN** two states have the same board, side, repetition count, and previous move but different game or no-capture progress
- **THEN** their v4 observations differ in at least one progress plane

### Requirement: V4 checkpoints are self-describing
The checkpoint loader SHALL create a 20-channel v4 network when a wrapped checkpoint declares `network_version=v4`, while continuing to load wrapped v3 and raw legacy checkpoints.

#### Scenario: Load models from three generations
- **WHEN** callers load a raw legacy checkpoint, a wrapped v3 checkpoint, and a wrapped v4 checkpoint
- **THEN** each model receives its matching observation shape without parameter-name heuristics

### Requirement: V3 champions can initialize v4
The system SHALL migrate a configured v3 checkpoint into generation-zero v4 by retaining compatible parameters and zero-initializing weights for only the two new input channels.

#### Scenario: Compare v3 and freshly migrated v4
- **WHEN** both models evaluate observations whose v4-only progress channels contain arbitrary values
- **THEN** their policy logits and scalar values are numerically equivalent before v4 training

### Requirement: V4 bootstrap is non-destructive
Automatic migration SHALL run only when the v4 champion does not exist and SHALL never overwrite the configured source checkpoint.

#### Scenario: Restart an established v4 run
- **WHEN** `models/v4/latest.pt` already exists
- **THEN** the loop loads that champion and does not repeat migration from v3
