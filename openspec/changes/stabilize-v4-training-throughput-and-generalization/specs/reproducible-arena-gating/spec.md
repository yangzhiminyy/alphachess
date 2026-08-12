## ADDED Requirements

### Requirement: Noise-free paired-opening evaluation
Arena SHALL evaluate candidate and champion from versioned legal openings in color-swapped pairs with deterministic move selection and root exploration noise disabled.

#### Scenario: Opening pair
- **WHEN** an opening is scheduled for evaluation
- **THEN** exactly one game SHALL assign the candidate each color under the same opening position and search budget

#### Scenario: Evaluation search
- **WHEN** Arena invokes MCTS
- **THEN** temperature SHALL be zero and no root Dirichlet noise SHALL be added

### Requirement: Periodic persistent candidates
The training loop SHALL preserve a candidate and its learner state across a configurable number of training batches before invoking Arena.

#### Scenario: Intermediate learner batch
- **WHEN** the candidate has not reached the configured Arena interval
- **THEN** its weights and optimizer state SHALL be saved atomically and the next batch SHALL continue training it without promotion evaluation

#### Scenario: Candidate rejected
- **WHEN** Arena rejects a candidate
- **THEN** its checkpoint and evidence SHALL be retained with a unique identity and the next learner SHALL start from the unchanged champion

### Requirement: Sequential promotion evidence
Arena SHALL evaluate configured cumulative checkpoints and SHALL promote only when the recorded sequential rule has sufficient evidence.

#### Scenario: Early decisive result
- **WHEN** candidate score crosses an early accept or reject threshold at a configured paired-game checkpoint
- **THEN** Arena SHALL stop scheduling later games and SHALL record the checkpoint and rule that decided the result

#### Scenario: Final promotion
- **WHEN** the maximum checkpoint is reached
- **THEN** promotion SHALL require both the configured score threshold and configured confidence-bound condition

### Requirement: Parallel and auditable Arena
Arena SHALL execute multiple games concurrently through bounded workers and SHALL persist enough evidence to reproduce every promotion decision.

#### Scenario: Arena record
- **WHEN** an Arena game completes
- **THEN** history SHALL record candidate/champion hashes, opening-suite version and ID, colors, seed, plies, result/cause, search settings, duration, and cumulative decision state

#### Scenario: Restart after Arena interruption
- **WHEN** the process restarts after only part of an Arena schedule completed
- **THEN** completed uniquely identified games SHALL remain auditable and SHALL not be mistaken for a completed promotion decision

