## ADDED Requirements

### Requirement: V3 checkpoints are self-describing
The system SHALL save v3 checkpoints with a format version, network version, generation, model configuration, state dictionary, and training metadata.

#### Scenario: Load a v3 checkpoint
- **WHEN** self-play, training, Arena, or model inspection loads a v3 checkpoint
- **THEN** the correct network and observation encoder are selected without inspecting parameter-name heuristics

### Requirement: Legacy checkpoints remain explicitly loadable
The model loader SHALL continue to recognize raw legacy state dictionaries and SHALL instantiate the legacy 15-plane network for them.

#### Scenario: Inspect existing v2 champion
- **WHEN** a caller loads `models/v2/latest.pt`
- **THEN** the legacy network loads successfully and is identified as legacy

### Requirement: Replay versions cannot be mixed silently
V3 training SHALL reject replay games or records that do not declare and satisfy the v3 observation contract.

#### Scenario: Legacy replay in v3 directory
- **WHEN** a v3 training window contains a 15-plane legacy record
- **THEN** the iteration stops with an actionable replay-version error before optimizing the candidate

### Requirement: Warm-up promotion uses persisted generation
The loop SHALL persist checkpoint generation and SHALL bypass Arena only while generation is below the configured warm-up promotion count.

#### Scenario: Service restart during warm-up
- **WHEN** the API restarts after promoting a v3 generation
- **THEN** the next run reads the persisted generation and does not restart the warm-up schedule from zero

### Requirement: Completed games are crash-resilient
The loop SHALL append and flush every completed self-play game without waiting for all games in the batch.

#### Scenario: Process interruption mid-batch
- **WHEN** the process exits after some workers complete but before the batch finishes
- **THEN** every previously completed and flushed game remains valid replay data

### Requirement: Phase progress and timing are observable
Training status SHALL expose network version, generation, phase, completed games in the current batch, self-play/training/Arena durations, and draw-cause counts.

#### Scenario: Diagnose a slow iteration
- **WHEN** a caller polls training status during or after an iteration
- **THEN** it can identify the active phase and compare phase duration, game progress, and draw causes without parsing logs
