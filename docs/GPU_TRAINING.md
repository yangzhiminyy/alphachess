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
.\.venv\Scripts\python.exe scripts/check_cuda.py --model models/v4/latest.pt
nvidia-smi
```

`models/v4/latest.pt` is the frozen generation-17 bootstrap for v4.1. After a new champion exists, check `models/v4_1/latest.pt` instead. Omitting `--model` constructs a fresh v4 network without modifying either model directory.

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

## Process-batched v4.1 self-play

The v4.1 loop runs Xiangqi state transitions and MCTS in spawned CPU actors. Exactly one evaluator in the parent process loads CUDA and services their bounded request queues. Start with the isolated configuration below; the full request is in [CORE_TRAINING.md](CORE_TRAINING.md).

```json
{
  "network_version": "v4",
  "device": "cuda",
  "selfplay_backend": "auto",
  "selfplay_workers": 6,
  "inference_batch_size": 8,
  "inference_wait_ms": 1.0,
  "inference_request_timeout_s": 30.0,
  "model_path": "models/v4_1/latest.pt",
  "data_dir": "data/selfplay_v4_1",
  "bootstrap_model_path": "models/v4/latest.pt",
  "arena_games": 96,
  "arena_interval_batches": 4,
  "generation_dir": "models/v4_1/generations",
  "arena_history_path": "models/v4_1/arena_history.jsonl",
  "run_manifest_path": "models/v4_1/run_manifest.json",
  "rejected_dir": "models/v4_1/rejected"
}
```

`selfplay_backend=auto` prefers process actors and can fall back to threads when process startup is unavailable. Use `process` to require actors or `thread` as a diagnostic rollback. CUDA must remain parent-owned; do not start one CUDA model in every actor.

The v4 topology is unchanged by v4.1, so the earlier P106-100 forward-pass baseline remains useful: a synthetic v3 forward pass improved from about 139 positions/s at batch 1 to 4,065 positions/s at batch 8 and 13,514 positions/s at batch 16. These are neural-only measurements, not expected game throughput; Python move generation and MCTS remain CPU work.

On 2026-08-11, a temporary-directory v4 smoke run migrated the trained generation-23 v3 champion, completed four concurrent four-ply games and one optimization epoch on the P106-100, and promoted v4 generation 1. It used `cuda:0`, reached a maximum inference batch of 4 and average batch of 2.52, and completed candidate training in 0.46 seconds. All 16 deliberately short smoke positions were draws, which also exercised the one-class replay fallback. No trusted `models/v4` or `data/v4` path was written.

### Isolated restart smoke

Before a long run, exercise the real training loop twice with Windows spawn actors:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_v41.py --device cpu --backend process --workers 2 --iterations 2 --games 2 --sims 0 --max-moves 1
```

The command creates a tiny generation-zero champion inside a temporary directory, trains a persistent format-5 candidate, starts a second run that must restore its optimizer/scheduler state, and verifies the run manifest and schema-2 replay. It also fingerprints `models/v4` and `data/v4` before and after the smoke. The temporary artifacts are removed automatically; pass an empty `--work-dir .smoke/v41-cuda` to retain a diagnostic run.

After the CPU process smoke passes, the equivalent CUDA check is:

```powershell
.\.venv\Scripts\python.exe scripts/smoke_v41.py --device cuda --backend process --workers 2 --iterations 2 --games 2 --sims 0 --max-moves 1 --work-dir .smoke/v41-cuda
```

The JSON result is successful only when the candidate remains generation 1, its batch/global-step counters advance across the second invocation, the champion hash stays fixed, every artifact path is isolated, and the requested process backend is actually used.

## Monitor the useful metrics

Task Manager's default GPU graph may show 3D activity rather than CUDA compute. Prefer:

```powershell
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
nvidia-smi dmon -s pucm
```

Also inspect `/api/train/status`. GPU percentage alone is not the optimization target; watch self-play positions/s, evaluator requests/s, average batch size, queue wait, forward/post-processing time, timeouts, errors, and the batch-size histogram.

Tuning guidance:

- If average batch size stays near 1, raise `selfplay_workers` before raising `inference_batch_size`.
- Start with six actors on the audited i9/P106 machine. If CPU load or system stability becomes poor, reduce to four.
- A larger wait can improve batching but adds latency; benchmark approximately 0.5–2 ms rather than changing it during a run.
- If request timeouts or evaluator errors are non-zero, stop the run and diagnose them instead of increasing worker count.
- GPU utilization will still oscillate because tree search runs between inference requests. Judge batching from `evaluator_metrics.average_batch_size`, not from a single `nvidia-smi` snapshot.
- Do not enlarge `inference_batch_size` beyond the number of concurrently active actors unless measurements justify it.

The current baseline and target benchmark fields are recorded in [V4_1_BASELINE.md](V4_1_BASELINE.md). Always stop training and wait for `running=false` before restarting Uvicorn or changing the Python implementation.
