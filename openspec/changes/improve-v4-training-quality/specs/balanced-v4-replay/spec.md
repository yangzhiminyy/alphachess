## ADDED Requirements

### Requirement: V4 replay is version isolated
V4 training SHALL accept only replay games declaring the v4 network/observation contract and records containing exactly 20 observation planes.

#### Scenario: V3 record appears in a v4 window
- **WHEN** a v4 replay window contains an 18-plane v3 record
- **THEN** candidate optimization stops with an actionable version or observation-shape error

### Requirement: Replay sampling balances terminal outcomes
Candidate training SHALL sample a configurable fraction of positions from decisive games (`z != 0`) and the remainder from drawn games (`z == 0`) without modifying stored terminal labels.

#### Scenario: Draw positions dominate the source pool
- **WHEN** 80% of source records are draws and the decisive sampling fraction is 0.5
- **THEN** a training epoch selects 50% decisive indices and 50% draw indices using replacement where necessary

#### Scenario: One outcome class is absent
- **WHEN** the replay window contains only draw records or only decisive records
- **THEN** training uses the available records and does not fail while attempting to satisfy the target ratio

### Requirement: Sampling balance is observable
Training status SHALL report source draw/decisive record counts and the configured decisive sampling fraction.

#### Scenario: Inspect a candidate training phase
- **WHEN** replay records have been loaded for v4 optimization
- **THEN** the status API exposes the source class counts and target decisive fraction without parsing JSONL files
