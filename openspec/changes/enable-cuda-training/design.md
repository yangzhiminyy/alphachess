## Context

The host has an NVIDIA P106-100 (Pascal compute capability 6.1), driver 566.14, and 6 GiB VRAM. CUDA 13 removed Pascal support, while the official PyTorch CUDA 12.6 index provides a CPython 3.14 Windows wheel. The current `torch 2.13.0+cpu` reports `torch.cuda.is_available() == False`.

The generic scripts already select CUDA, but the Xiangqi-specific self-play and arena paths load checkpoints with `map_location='cpu'`, leave models on CPU, and construct CPU observations. The iterative loop therefore needs one device contract propagated through all three phases.

## Goals / Non-Goals

**Goals:**

- Install an official CUDA 12.6 PyTorch build compatible with Python 3.14 and Pascal.
- Select one device consistently for self-play, candidate training, and arena evaluation.
- Prefer CUDA automatically when available while allowing explicit CPU use.
- Fail clearly when CUDA is explicitly required but unavailable.
- Verify real CUDA allocation and inference, not only driver visibility.

**Non-Goals:**

- Batched MCTS inference, multi-GPU execution, mixed precision, or distributed actors.
- CUDA 13 support on Pascal hardware.
- Changing the policy network architecture or search algorithm.

## Decisions

### Central device resolver

`resolve_torch_device()` accepts `auto`, `cpu`, `cuda`, and normal PyTorch CUDA indices. `auto` chooses CUDA when PyTorch reports it available. An explicit CUDA request validates availability and device index and raises an actionable error instead of falling back.

The `ALPHACHESS_DEVICE` environment variable is used only when no request value is supplied. Request/config values take precedence.

### Propagate one device through the iterative loop

`TrainLoopConfig.device` is resolved once per loop start and copied into `SelfPlayConfig` and both strict arena policies. Candidate optimization uses the same resolved device. Status reports the resolved device and GPU name.

Standalone legacy self-play and arena calls also default to `auto` through their configs/parameters.

### Use CUDA 12.6 runtime wheels

Install `torch 2.13.0+cu126` from the official PyTorch wheel index. CUDA 12.6 is selected because NVIDIA documents Pascal support through CUDA 12.x and removal in CUDA 13. The existing driver is new enough to load the CUDA 12.6 runtime bundled with the wheel.

The installation is defined in a separate GPU requirements file so CPU-only environments can still use the base requirements.

## Risks / Trade-offs

- **Single-state MCTS inference may not saturate the GPU** → Verify GPU use now; defer batching to a performance change.
- **6 GiB VRAM is limited** → Keep both arena models on the same device only during evaluation; current models fit comfortably.
- **Replacing PyTorch while Uvicorn is running can lock DLLs** → Stop training and the service before installation, then restart it with the same interpreter.
- **Global Python environment changes affect other projects** → Pin the exact official wheel in `requirements-gpu.txt` and report the installed build.

## Migration Plan

1. Stop the active training request and Uvicorn process.
2. Install the official CUDA 12.6 PyTorch wheel.
3. Verify `torch.cuda.is_available()`, device name, allocation, and model inference.
4. Restart Uvicorn and run a minimal CUDA self-play search.
5. Retain `device='cpu'` as a rollback option.

## Open Questions

None.
