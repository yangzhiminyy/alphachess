# V4.1 Self-Play Benchmark

## Purpose

`scripts/benchmark_v41.py` is a read-only throughput benchmark. It loads an existing checkpoint, warms up the selected device, runs self-play entirely in memory, and prints one JSON document to standard output. It does not write models, replay files, or training status.

The benchmark records:

- wall time, completed games and positions;
- positions/second and games/hour;
- evaluator request, timing, queue-wait and batch-histogram metrics;
- model generation and SHA-256 identity;
- Python/PyTorch/CUDA and active-GPU information.

## Reproduction

Run from the repository root with the project virtual environment. The command is Windows `spawn` safe because execution is protected by a `__main__` guard and actor targets live in an importable module.

```powershell
.\.venv\Scripts\python.exe scripts\benchmark_v41.py `
  --model models\v4\generations\generation_0017.pt `
  --device cuda `
  --backend process `
  --workers 4 `
  --batch 8 `
  --wait-ms 1 `
  --games 4 `
  --sims 2 `
  --max-moves 4 `
  --seed 20260812
```

Change `--backend` between `thread` and `process`, and `--workers` between `2` and `4`, to reproduce the smoke matrix below. `--wait` is accepted as an alias for `--wait-ms`.

## Generation-17 smoke matrix

Run on 2026-08-12 using:

- model: `models/v4/generations/generation_0017.pt`;
- SHA-256: `62a3865af216ac29978ecdc95087f1a36c0ebd913e13fdd57341ddba44460b60`;
- Python 3.14.6, PyTorch 2.13.0+cu126;
- NVIDIA P106-100, compute capability 6.1, 6143.88 MiB, CUDA runtime 12.6;
- 4 games, 2 simulations/move, maximum 4 moves, inference batch 8, wait 1 ms;
- all runs completed 4 games and 16 positions with zero evaluator errors/timeouts.

| Backend | Workers | Wall (s) | Positions/s | Games/hour | Requests | Forward calls | Avg batch | Max batch | Avg queue wait (ms) | Batch histogram | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| thread | 2 | 0.454 | 35.265 | 31,738 | 36 | 20 | 1.800 | 2 | 9.139 | `1:4, 2:16` | 36.56 |
| thread | 4 | 0.277 | 57.680 | 51,912 | 36 | 15 | 2.400 | 3 | 8.087 | `1:1, 2:7, 3:7` | 36.56 |
| process | 2 | 3.507 | 4.562 | 4,106 | 36 | 19 | 1.895 | 2 | 6.559 | `1:2, 2:17` | 28.43 |
| process | 4 | 3.814 | 4.195 | 3,775 | 36 | 14 | 2.571 | 4 | 3.514 | `1:2, 2:5, 3:4, 4:3` | 28.43 |

Every game ended at the deliberately tiny four-move limit, so games/hour is only a smoke-test projection and is not a playing-strength or full-training estimate.

## Interpretation

The thread backend wins this deliberately tiny wall-clock test because process startup takes roughly 3.5 seconds and only 16 positions are generated. That fixed startup cost is amortized in normal 100–150-move self-play batches.

The process path nevertheless demonstrates the intended concurrency behavior: four actors reached batch 4, reduced forward calls from 20 in the two-thread case to 14, and reduced average inference queue wait to 3.5 ms. A later steady-state benchmark must use enough games and moves to amortize spawn time before selecting the production actor count. Neural requests/second, completed positions/second, and games/hour—not the Task Manager GPU percentage alone—remain the selection criteria.
