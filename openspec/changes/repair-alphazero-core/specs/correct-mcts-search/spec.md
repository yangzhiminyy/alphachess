## ADDED Requirements

### Requirement: Values use the side-to-move perspective
Every MCTS implementation SHALL interpret policy-network and terminal values from the current player at the evaluated state and SHALL negate the value exactly once when crossing each parent-child boundary.

#### Scenario: Immediate winning action
- **WHEN** one root action reaches a terminal loss for the child player and another action evaluates as a draw
- **THEN** search assigns the winning action a positive root value and visits it more often than the drawing action

#### Scenario: Child selection
- **WHEN** a child has a positive mean value for the child player
- **THEN** its exploitation contribution is negative when scored by the parent player

### Requirement: Terminal values are exact
MCTS SHALL use the game result for terminal states without invoking the policy-value function for a heuristic replacement.

#### Scenario: Terminal leaf reached
- **WHEN** a simulation reaches a checkmate, captured-king result, or draw recognized by the game
- **THEN** the exact result is backed up and the policy-value function is not called for that leaf

### Requirement: Exploration noise is root-only
MCTS SHALL apply Dirichlet noise only while expanding the search root when root exploration is enabled.

#### Scenario: Descendant expansion
- **WHEN** a simulation expands a non-root node
- **THEN** the node priors equal the normalized masked policy without Dirichlet mixing

### Requirement: Returned policy honors temperature
Generic and Xiangqi-specific search SHALL derive action probabilities from visit counts using the requested temperature.

#### Scenario: Zero temperature
- **WHEN** temperature is zero or effectively zero
- **THEN** the returned policy is one-hot at an action with maximum visit count

