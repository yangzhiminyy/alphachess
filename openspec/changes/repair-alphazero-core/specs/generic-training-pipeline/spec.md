## ADDED Requirements

### Requirement: Generic self-play uses the current framework API
The generic self-play command SHALL construct and invoke `GenericMCTS` using its supported arguments and SHALL accept both neural and uniform policy-value functions.

#### Scenario: One self-play game
- **WHEN** the command runs one game with a positive simulation count and move limit
- **THEN** it produces a JSONL game containing an absolute result and zero or more valid training records without interface or tensor-conversion errors

### Requirement: Training labels preserve player perspective
Self-play SHALL assign each record a value target from the player-to-move perspective recorded before its action.

#### Scenario: Red wins
- **WHEN** the absolute game result is a red win
- **THEN** red-to-move records receive `z=1` and black-to-move records receive `z=-1`

#### Scenario: Move limit draw
- **WHEN** a game reaches its configured move limit without a terminal result
- **THEN** all recorded positions receive `z=0`

### Requirement: Generic training consumes project JSONL data
The generic training command SHALL convert sparse JSONL records into the tuple format required by `AlphaZeroDataset` and `Trainer` and SHALL save a loadable model state dictionary.

#### Scenario: Legacy plane layout
- **WHEN** a record contains 15 planes flattened to 90 squares and a sparse policy dictionary
- **THEN** training reshapes it to `15 x 10 x 9`, builds an 8,100-element policy target, and performs configured epochs

#### Scenario: Generic plane layout
- **WHEN** a record already contains a `15 x 10 x 9` observation
- **THEN** training consumes it without an additional incompatible tensor conversion

