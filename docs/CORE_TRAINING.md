# AlphaZero Core Training Workflow

This document describes the canonical local workflow for the v4.1 training pipeline introduced by the OpenSpec change `stabilize-v4-training-throughput-and-generalization`.

## Value and search conventions

Policy-value functions, terminal adapters, and MCTS nodes use values from the current side-to-move perspective. Backing a value from a child to its parent negates it exactly once.

- Self-play enables root Dirichlet noise and uses the configured temperature schedule.
- Arena disables root noise, uses `tau=0`, starts from versioned legal openings, and plays each opening with colors swapped.
- External policy action IDs remain the existing 8,100 `from_square * 90 + to_square` values.

## Isolated v4.1 paths

The completed v4 run is a frozen bootstrap and rollback source:

- frozen champion: `models/v4/latest.pt`, generation 17;
- frozen replay: `data/v4`;
- new v4.1 champion: `models/v4_1/latest.pt`;
- new v4.1 replay: `data/selfplay_v4_1`;
- v4.1 generations: `models/v4_1/generations`;
- rejected candidates: `models/v4_1/rejected`;
- Arena history: `models/v4_1/arena_history.jsonl`;
- run manifest: `models/v4_1/run_manifest.json`.

Do not point `model_path` at `bootstrap_model_path`. A fresh v4.1 run reads generation 17 once as its bootstrap but never overwrites `models/v4` or `data/v4`.

Existing wrapped v4 checkpoints and JSONL replay remain readable because v4.1 retains the `(20, 10, 9)` observation shape and 8,100-action output. v3 and legacy data remain explicit compatibility modes and must use separate directories.

## Start the API

Activation is optional; using the virtual-environment interpreter directly also avoids PowerShell execution-policy problems:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

If port 8000 is already occupied, stop the old API process before restarting. Restarting is required after changing Python source code.

Open the training console at:

```text
http://127.0.0.1:8000/web/train.html
```

## Recommended v4.1 launch

The Web UI contains the same defaults as `TrainLoopBody` and `TrainLoopConfig`. The equivalent PowerShell request is:

```powershell
$body = @{
    network_version = "v4"
    device = "cuda"
    model_path = "models/v4_1/latest.pt"
    data_dir = "data/selfplay_v4_1"
    bootstrap_model_path = "models/v4/latest.pt"
    generation_dir = "models/v4_1/generations"
    rejected_dir = "models/v4_1/rejected"
    arena_history_path = "models/v4_1/arena_history.jsonl"
    run_manifest_path = "models/v4_1/run_manifest.json"

    games_per_batch = 32
    sims_per_move = 100
    max_moves = 150
    selfplay_workers = 6
    selfplay_backend = "auto"
    inference_batch_size = 8
    inference_wait_ms = 1.0
    inference_request_timeout_s = 30.0
    worker_shutdown_timeout_s = 10.0

    train_epochs = 1
    train_batch_size = 128
    train_lr = 0.0003
    train_min_lr = 0.00003
    train_weight_decay = 0.0001
    train_warmup_steps = 500
    train_decay_steps = 20000
    gradient_clip_norm = 1.0
    validation_fraction = 0.10
    validation_seed = 20260812
    early_stopping_patience = 3
    early_stopping_min_delta = 0.001

    replay_window_files = 50
    replay_max_samples = 80000
    replay_max_positions_per_game = 64
    decisive_replay_fraction = 0.40
    repetition_replay_fraction = 0.30
    move_limit_replay_fraction = 0.15
    other_draw_replay_fraction = 0.15
    move_limit_value_weight = 0.05
    mirror_probability = 0.50

    arena_games = 96
    arena_sims = 100
    arena_interval_batches = 4
    arena_workers = 6
    arena_seed = 20260812
    arena_checkpoints = @(16, 32, 96)
    arena_accept_thresholds = @(0.65, 0.60, 0.55)
    arena_reject_thresholds = @(0.35, 0.40, 0.55)
    arena_confidence_z = 1.6448536269514722
    warmup_generations = 0
    max_iterations = 100
} | ConvertTo-Json

Invoke-RestMethod -Method Post `
    -Uri http://127.0.0.1:8000/api/train/start `
    -ContentType "application/json" `
    -Body $body
```

Omitting `arena_games` also resolves to the v4 default of 96. Setting it to zero explicitly disables the gate and directly promotes trained candidates; that option is intended only for debugging.

## What one v4.1 cycle does

1. Stable-champion self-play runs in CPU actors. With `selfplay_backend=auto`, process actors are preferred and `thread` remains the explicit fallback.
2. One parent-owned evaluator loads the CUDA model, batches legal-action requests, and routes results back to actors. Child actors never initialize CUDA.
3. Completed games enter replay with game identity, source, result, terminal cause, and per-position search targets. Interrupted games do not enter replay.
4. Replay sampling selects games by decisive, repetition, move-limit, and other-draw strata before capping positions from each game.
5. Move-limit records retain their policy targets but use the configured low value weight instead of being treated as certain draws. Exact left-right augmentation is applied probabilistically.
6. The learner trains sparse legal-action targets, keeps whole games out for validation, clips gradients, and records separate policy/value/KL/value-accuracy metrics.
7. Optimizer, scheduler, global step, source champion, and candidate progress persist across compatible batches.
8. After the configured candidate interval, Arena evaluates paired fixed openings at cumulative checkpoints. Early thresholds can stop at 16 or 32 games; the final 96-game promotion also requires its one-sided confidence lower bound to exceed 0.50.

Rejected candidates and their evidence are retained under `models/v4_1/rejected`. A promoted candidate is atomically installed as the champion and copied to the generation directory.

## Monitor and stop

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/train/status |
    ConvertTo-Json -Depth 10

Invoke-RestMethod -Method Post http://127.0.0.1:8000/api/train/stop
```

The status payload and Web UI report:

- requested/effective self-play backend and active device;
- batch progress, self-play positions/s, phase durations, and replay preparation time;
- evaluator request count, batch histogram, average/max batch, queue wait, forward/post-processing time, timeouts, errors, and liveness;
- raw and sampled replay strata;
- separate train and validation metrics;
- learner resume state and candidate batch count;
- the latest Arena score, sequential decision, and promotion evidence.

A stop request is cooperative. Completed JSONL games remain durable, while interrupted games are excluded. Wait for `running=false` before restarting the API or starting another run.

## Generic one-shot compatibility workflow

The older generic path remains available for experiments:

```powershell
.\.venv\Scripts\python.exe scripts\self_play_generic.py --games 10 --sims 100 --out data\new\selfplay.jsonl
.\.venv\Scripts\python.exe scripts\train_generic.py --data data\new\selfplay.jsonl --model_out models\generic_latest.pt --epochs 10
```

The generic trainer accepts both `15 x 90` legacy planes and native `15 x 10 x 9` planes. It is not replay-compatible with v4/v4.1.

## Independent evaluation and rollback

Evaluate two saved generations outside the training loop:

```powershell
.\.venv\Scripts\python.exe scripts\arena.py `
  --engine-a mcts_nn --model-a models\v4_1\generations\generation_0002.pt --sims-a 100 `
  --engine-b mcts_nn --model-b models\v4_1\generations\generation_0001.pt --sims-b 100 `
  --games 32 --workers 6 --seed 20260812 --device cuda `
  --output models\v4_1\independent_arena.json
```

Before rollback, stop training and compare the target snapshot against the current champion. Resume a rollback in another experiment directory rather than overwriting Arena history or generation snapshots.

## Verification

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
openspec validate stabilize-v4-training-throughput-and-generalization --type change --strict
```

The baseline and compatibility evidence are recorded in [V4_1_BASELINE.md](V4_1_BASELINE.md).
