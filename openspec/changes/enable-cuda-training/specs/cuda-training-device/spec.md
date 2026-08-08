## ADDED Requirements

### Requirement: Training device is resolved consistently
The iterative training loop SHALL resolve one requested device and use it for neural self-play, candidate optimization, and candidate-versus-champion evaluation.

#### Scenario: CUDA auto selection
- **WHEN** device is `auto` and CUDA-enabled PyTorch reports an available GPU
- **THEN** all neural models and their observation/batch tensors are placed on CUDA

#### Scenario: CPU override
- **WHEN** device is explicitly `cpu`
- **THEN** all phases run on CPU even if CUDA is available

### Requirement: Explicit CUDA failures are visible
The device resolver SHALL reject an explicit CUDA request when CUDA is unavailable or the requested device index does not exist.

#### Scenario: CPU-only PyTorch with CUDA request
- **WHEN** device is `cuda` and `torch.cuda.is_available()` is false
- **THEN** training stops with an actionable error rather than silently selecting CPU

### Requirement: Active device is observable
Training status SHALL include the resolved device and GPU name when applicable.

#### Scenario: CUDA status
- **WHEN** training starts on the first CUDA device
- **THEN** the status endpoint identifies `cuda:0` and the NVIDIA device name

