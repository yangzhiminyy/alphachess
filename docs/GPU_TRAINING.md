# GPU Training on NVIDIA Pascal

AlphaChess uses a single configured torch device for neural self-play, candidate optimization, and candidate/champion arena evaluation.

## P106-100 compatibility

The P106-100 is a Pascal compute-capability 6.1 GPU. NVIDIA supports Pascal through CUDA 12.x and removed Pascal support in CUDA 13, so this project pins the official PyTorch CUDA 12.6 wheel.

## Install

Create a project-local virtual environment, then install both the application and CUDA dependencies. Stop the API first if it is already running from this virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt -r requirements-gpu.txt
```

Activation is optional. On PowerShell systems that block scripts, either keep using the explicit interpreter path above or allow activation only for the current terminal session:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

The process-scoped policy is discarded when that PowerShell window closes.

The CUDA runtime is bundled with the PyTorch wheel; a separate CUDA Toolkit installation is not required for normal PyTorch execution. A compatible NVIDIA driver is still required.

## Verify

```powershell
.\.venv\Scripts\python.exe scripts/check_cuda.py --model models/latest.pt
nvidia-smi
```

Successful output must include:

- a torch version ending in `+cu126`, not `+cpu`;
- `cuda_available=True`;
- `active_device=cuda:0`;
- policy and value tensors on `cuda:0`;
- non-zero allocated GPU memory.

## Select a device

The training API and Web UI accept:

- `auto`: use `cuda:0` when available, otherwise CPU;
- `cuda` or `cuda:0`: require the NVIDIA GPU and fail clearly if unavailable;
- `cpu`: force CPU execution.

For unattended GPU runs, select `cuda` rather than `auto` so a broken CUDA environment cannot silently start a slow CPU job.

The environment variable `ALPHACHESS_DEVICE` is used when a caller does not supply a device value.

## Performance note

Current MCTS performs one network inference at a time. CUDA will be used, but utilization may fluctuate and may remain below full saturation. Batched inference and parallel self-play are separate performance improvements.
