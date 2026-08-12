## ADDED Requirements

### Requirement: Promoted generations are retained
Every promoted v4 candidate SHALL be saved under a generation-specific immutable path in addition to becoming `latest.pt`.

#### Scenario: Promote generation twelve
- **WHEN** a generation-12 candidate passes its promotion rule
- **THEN** both `generations/generation_0012.pt` and `latest.pt` contain that self-describing checkpoint

### Requirement: Arena decisions are durable
Every candidate-versus-champion Arena SHALL append and flush a structured history record containing iteration, generations, game counts, wins, draws, losses, score, duration, and model paths.

#### Scenario: Candidate is rejected
- **WHEN** a candidate completes Arena below the promotion threshold
- **THEN** its result remains in Arena history after the next iteration or service restart

### Requirement: Evaluation defaults reduce gate variance
Fresh v4 training SHALL default to at least 10 color-balanced Arena games while retaining an explicit configuration override.

#### Scenario: Start v4 with API defaults
- **WHEN** a caller omits `arena_games`
- **THEN** each post-warm-up promotion decision uses 10 games with equal color allocation

### Requirement: Last Arena evidence remains visible
Training status SHALL retain the last completed Arena score, promotion decision, and detailed result while later self-play is running.

#### Scenario: Poll during the next self-play batch
- **WHEN** the previous candidate was rejected and the next batch has begun
- **THEN** status still exposes that rejection and its Arena result rather than resetting them to null
