## ADDED Requirements

### Requirement: Accepted model drives later self-play
The iterative training loop SHALL use the current champion network for self-play whenever a compatible champion checkpoint exists and neural self-play is enabled.

#### Scenario: Bootstrap without champion
- **WHEN** the first iteration starts without a champion checkpoint
- **THEN** it uses the baseline policy for data generation and promotes the first successfully trained candidate as the initial champion

#### Scenario: Champion exists
- **WHEN** a later iteration starts with a champion checkpoint
- **THEN** self-play loads that checkpoint and uses its policy and value predictions in MCTS

### Requirement: Training uses bounded replay
The training loop SHALL combine recent self-play files up to configured file and sample limits, preferring the newest samples when the cap is exceeded.

#### Scenario: Replay sample cap
- **WHEN** recent files contain more samples than the configured maximum
- **THEN** only the newest maximum number of samples are used for candidate training

### Requirement: Candidate promotion is gated
The training loop SHALL train to a candidate path without overwriting an existing champion and SHALL promote the candidate only after it meets the configured color-balanced arena score.

#### Scenario: Candidate accepted
- **WHEN** candidate score is greater than or equal to the promotion threshold
- **THEN** the candidate atomically replaces the champion and the next iteration uses it

#### Scenario: Candidate rejected
- **WHEN** candidate score is below the promotion threshold
- **THEN** the champion remains unchanged and the candidate is retained separately for inspection

### Requirement: Iteration failures stop the loop
The training loop SHALL expose a failure message and stop subsequent iterations when self-play, training, model loading, or evaluation fails.

#### Scenario: Incompatible checkpoint
- **WHEN** a configured champion cannot be loaded by the selected network
- **THEN** the loop reports the error and does not silently continue as neural self-play
