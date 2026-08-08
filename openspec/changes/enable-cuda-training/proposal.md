## Why

The active training service uses a CPU-only PyTorch build and the Xiangqi self-play and arena paths explicitly keep models and observations on CPU. This prevents the available NVIDIA P106-100 from accelerating any phase of iterative training.

## What Changes

- Add one shared `auto`, `cuda`, or `cpu` device resolver with explicit CUDA validation.
- Move Xiangqi neural self-play models and observations to the resolved device.
- Move candidate/champion arena models and observations to the training device.
- Use the same requested device for self-play, optimization, and evaluation in the iterative loop.
- Expose active/requested device through the training API, Web UI, status, and diagnostics.
- Add a Pascal-compatible CUDA 12.6 PyTorch environment definition and verification command.

## Capabilities

### New Capabilities

- `cuda-training-device`: Consistent, validated device selection across neural self-play, model optimization, and arena evaluation.
- `cuda-runtime-environment`: Reproducible installation and verification of a CUDA-enabled PyTorch build compatible with the project's NVIDIA Pascal GPU.

### Modified Capabilities

None.

## Impact

- Device/runtime helpers under `xq/`.
- Self-play, iterative training, arena, API request/status, and training Web UI.
- Python dependency files and GPU setup documentation.
- The currently running CPU training service must be restarted after replacing PyTorch.
