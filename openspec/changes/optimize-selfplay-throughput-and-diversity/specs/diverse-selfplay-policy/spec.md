## ADDED Requirements

### Requirement: Temperature is applied exactly once
The self-play system SHALL store the normalized MCTS visit distribution as the policy target and SHALL apply the configured temperature exactly once when sampling an action.

#### Scenario: Late-game sampling
- **WHEN** self-play reaches a ply using a non-unit temperature
- **THEN** the move is sampled from one temperature-adjusted distribution and the stored policy target remains the unadjusted normalized visit distribution

### Requirement: Exploration schedule is configurable
The training API and Web UI SHALL expose the early exploration ply count, early temperature, and late temperature, and SHALL pass them unchanged to every self-play worker.

#### Scenario: Extended early exploration
- **WHEN** a run requests 30 early exploration plies
- **THEN** plies zero through 29 use the early temperature and later plies use the late temperature

### Requirement: V3 observations expose repetition context
The v3 observation SHALL encode the current board, side to move, current-position occurrence information, and the previous move endpoints.

#### Scenario: Same board with different history
- **WHEN** two states have the same board and side to move but different occurrence counts or previous moves
- **THEN** their v3 observation tensors differ while preserving the same spatial shape contract

### Requirement: Xiangqi no-move positions are losses
The game adjudicator SHALL declare the side to move the loser whenever it has no legal move, whether or not its king is currently attacked.

#### Scenario: Stalemated side
- **WHEN** the side to move is not in check but has no legal move
- **THEN** the opponent is declared the winner rather than the game being declared a draw

### Requirement: Draw causes are observable
Self-play SHALL distinguish repetition, move-limit, and rule-adjudicated draws in game metadata and aggregate those causes in training status.

#### Scenario: Threefold repetition
- **WHEN** a game ends because its current Zobrist position reaches the repetition threshold
- **THEN** the saved game and training status identify the result cause as repetition
