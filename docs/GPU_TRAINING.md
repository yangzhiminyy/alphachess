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
.\.venv\Scripts\python.exe scripts/check_cuda.py --model models/v3/latest.pt
nvidia-smi
```

Omit `--model` before the first v3 champion exists; the check then constructs a fresh v3 network.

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

## Batched self-play

The v3 loop runs multiple CPU-side games and sends their requests to one bounded GPU queue. Start with:

```json
{
  "network_version": "v3",
  "device": "cuda",
  "selfplay_workers": 8,
  "inference_batch_size": 8,
  "inference_wait_ms": 2.0,
  "model_path": "models/v3/latest.pt",
  "data_dir": "data/v3"
}
```

Measured on the local NVIDIA P106-100 with PyTorch 2.13.0+cu126 (2026-08-09), a synthetic v3 forward pass improved from about 139 positions/s at batch 1 to 4,065 positions/s at batch 8 and 13,514 positions/s at batch 16. An eight-game short self-play smoke run reached a maximum inference batch of 8 and an average batch of 4.68. These are smoke measurements, not expected full-game throughput; legal move generation and MCTS remain CPU work.

Tuning guidance:

- If average batch size stays near 1, raise `selfplay_workers` before raising `inference_batch_size`.
- If the CPU is saturated or the machine becomes unstable, reduce workers to 4.
- A larger wait can improve batching but adds latency; keep it around 1–3 ms.
- GPU utilization will still oscillate because tree search runs between inference requests. Judge batching from `evaluator_metrics.average_batch_size`, not from a single `nvidia-smi` snapshot.
