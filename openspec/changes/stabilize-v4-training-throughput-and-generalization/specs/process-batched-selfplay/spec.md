## ADDED Requirements

### Requirement: Spawn-safe CPU self-play actors
The training system SHALL support multiple spawned CPU actors that execute Xiangqi state transitions and MCTS without initializing or loading a CUDA model in actor processes.

#### Scenario: Process self-play on CUDA
- **WHEN** process self-play is selected with a CUDA champion
- **THEN** exactly one parent-owned inference service SHALL load the CUDA model and every actor SHALL obtain policy/value results through bounded IPC

#### Scenario: Thread fallback
- **WHEN** the configured backend is `thread` or process startup is explicitly unavailable
- **THEN** the system SHALL retain the existing bounded threaded self-play path and report the effective backend

### Requirement: Batched remote inference
The inference service SHALL combine compatible actor requests up to the configured maximum batch size or wait deadline and SHALL return legal-action probabilities and values to the matching request.

#### Scenario: Vectorized legal support
- **WHEN** a neural batch contains positions with different legal action counts
- **THEN** the service SHALL apply a padded validity mask, normalize each row only across its legal actions, and return no probability for padding or illegal actions

#### Scenario: Observable batching
- **WHEN** a self-play batch completes
- **THEN** status SHALL expose request count, forward calls, average and maximum batch size, queue wait, inference/post-processing time, and positions per second

### Requirement: Bounded cancellation and failure handling
The process coordinator SHALL terminate or join only the child actors it created and SHALL never leave a training request blocked indefinitely.

#### Scenario: User requests stop
- **WHEN** training stop is requested during process self-play
- **THEN** actors SHALL stop before starting another search, incomplete games SHALL not enter replay, and all owned workers and inference requests SHALL be cleaned up within a bounded timeout

#### Scenario: Actor fails
- **WHEN** an actor exits unexpectedly or a request times out
- **THEN** the iteration SHALL fail with an actionable error, remaining workers SHALL be stopped, and no partial game SHALL be recorded as complete

