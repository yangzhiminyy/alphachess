## ADDED Requirements

### Requirement: Expansion reuses legal actions
MCTS SHALL generate a state's legal moves at most once per node expansion and SHALL reuse the result for terminal adjudication, prior masking, child creation, and selected-move lookup.

#### Scenario: Non-terminal leaf expansion
- **WHEN** MCTS expands a non-terminal leaf
- **THEN** one legal-move generation supplies both the evaluator's legal action indices and the node's concrete child moves

### Requirement: Neural evaluation returns sparse legal priors
The evaluator SHALL normalize policy logits over legal action indices only and SHALL return only legal action priors plus the scalar value.

#### Scenario: Position with forty legal moves
- **WHEN** the network emits 8,100 logits for a position with forty legal actions
- **THEN** the evaluator returns forty normalized priors whose sum is one

### Requirement: CUDA requests are batched through one model
Concurrent self-play workers SHALL share one device-resident model and a bounded evaluator that combines pending requests up to the configured batch size or wait deadline.

#### Scenario: Simultaneous leaf requests
- **WHEN** several workers request neural evaluation within the batching window
- **THEN** the evaluator completes them with one batched forward call and routes each result to the requesting worker

### Requirement: Single-request and CPU fallback remain supported
The evaluator SHALL preserve correct inference with one worker, batch size one, and an explicitly selected CPU device.

#### Scenario: Deterministic test configuration
- **WHEN** batching is configured with one worker and batch size one on CPU
- **THEN** self-play completes without starting duplicate model instances or requiring CUDA

### Requirement: Search work is reused within a game
Self-play SHALL retain the selected MCTS child as the next root when it is safe to do so and SHALL detach discarded ancestors.

#### Scenario: Selected child becomes root
- **WHEN** a self-play move selects an expanded child
- **THEN** the following search starts from that child's accumulated statistics and adds fresh root exploration noise exactly once

### Requirement: Batching telemetry is reported
The training status SHALL report evaluator request count, forward-call count, average batch size, maximum batch size, and evaluated positions per second.

#### Scenario: Batched self-play status
- **WHEN** a batch of games completes neural self-play
- **THEN** status exposes non-zero evaluator metrics that can distinguish batch-one execution from combined inference
