## ADDED Requirements

### Requirement: Persistent optimization state
The v4 learner SHALL atomically persist and restore optimizer state, scheduler state, global step, source champion identity, and learner configuration together with candidate progress.

#### Scenario: Resume compatible candidate
- **WHEN** training resumes with a candidate whose source champion and optimization configuration match
- **THEN** optimizer momentum, scheduler position, and global step SHALL continue from the saved state

#### Scenario: Load legacy checkpoint
- **WHEN** a v4 checkpoint contains weights but no learner state
- **THEN** the learner SHALL initialize new optimization state, preserve the weights, and report that initialization in status metadata

### Requirement: Game-separated validation
The learner SHALL deterministically assign complete games to either training or validation and SHALL never optimize on validation positions.

#### Scenario: Positions from one game
- **WHEN** replay records share one game ID
- **THEN** every record from that game SHALL appear in exactly one of training or validation

#### Scenario: Validation reporting
- **WHEN** an optimization pass completes
- **THEN** status SHALL report separate train and validation policy loss, value loss, masked policy divergence, value sign accuracy, sample counts, learning rate, and clipping statistics

### Requirement: Legal-action sparse policy loss
The learner SHALL compute policy cross-entropy only over the legal action IDs carried by each MCTS target and SHALL not allocate a dense 8,100-element probability target for every sample.

#### Scenario: Illegal high logit
- **WHEN** a model emits a high logit for an action absent from a sample's legal support
- **THEN** that action SHALL not enter the sample's policy normalization or policy loss

#### Scenario: Variable action counts
- **WHEN** samples in one batch contain different legal action counts
- **THEN** padding SHALL contribute zero target probability and zero loss

### Requirement: Exact left-right augmentation
The learner SHALL optionally mirror Xiangqi observations and action targets across the vertical board axis without changing values or terminal semantics.

#### Scenario: Mirror twice
- **WHEN** any supported v4 sample is mirrored twice
- **THEN** its planes, sparse actions, probabilities, and value SHALL equal the original sample

#### Scenario: Mirrored legal action
- **WHEN** a legal move and its observation are mirrored
- **THEN** the remapped source/destination action SHALL be legal in the mirrored state representation

