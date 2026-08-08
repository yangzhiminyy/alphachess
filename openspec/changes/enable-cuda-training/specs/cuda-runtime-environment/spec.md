## ADDED Requirements

### Requirement: GPU dependency install is reproducible
The repository SHALL provide a dependency definition for an official CUDA 12.6 PyTorch wheel compatible with Windows and the supported Python version.

#### Scenario: GPU requirements installation
- **WHEN** a user installs the GPU requirements on the target host
- **THEN** PyTorch reports a CUDA 12.6 build rather than a `+cpu` build

### Requirement: CUDA execution is verified
The setup workflow SHALL verify driver visibility, PyTorch CUDA availability, real CUDA memory allocation, and network inference on the GPU.

#### Scenario: Successful verification
- **WHEN** the CUDA runtime and P106-100 are compatible
- **THEN** a model forward pass completes on CUDA and NVIDIA tooling reports the Python process using GPU memory
