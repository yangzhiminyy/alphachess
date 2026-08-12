from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field, model_validator
from typing import Optional, List, Dict, Literal, Tuple
import uuid
import math

from xq import GameState, constants as C, Move, legal_move_mask, alphabeta_search, MCTS
import threading

app = FastAPI(title="Xiangqi API", version="0.2.0")

# CORS for browser frontend
try:
    from fastapi.middleware.cors import CORSMiddleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
except Exception:
    pass

# Serve static frontend under /web
try:
    from fastapi.staticfiles import StaticFiles
    import os
    static_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'web')
    if os.path.isdir(static_dir):
        app.mount("/web", StaticFiles(directory=static_dir, html=True), name="web")
except Exception:
    pass

games: Dict[str, GameState] = {}
_loaded_model = None
_model_path_cache = "models/v4/latest.pt"
_model_type_cache = "v4"
_training_lock = threading.Lock()
_training_thread: Optional[threading.Thread] = None


def _load_model(model_path: str):
    """Load a versioned v4/v3 checkpoint or a compatible historical checkpoint."""
    import os
    
    if not os.path.exists(model_path):
        return None, None
    
    try:
        from xq.model_io import load_checkpoint

        checkpoint = load_checkpoint(model_path, "cpu")
        checkpoint.model.eval()
        return checkpoint.model, checkpoint.network_version
    except Exception as e:
        # Retain support for raw checkpoints from the older generic framework.
        try:
            import torch
            from alphazero.network import create_xiangqi_net

            state_dict = torch.load(model_path, map_location="cpu")
            if not isinstance(state_dict, dict) or not any("bn" in key for key in state_dict):
                raise e
            model = create_xiangqi_net()
            model.load_state_dict(state_dict)
            model.eval()
            return model, "generic"
        except Exception:
            print(f"Error loading model: {e}")
            return None, None


def _sq_to_coord(sq: int, one_based: bool = False) -> str:
    f = C.file_of(sq)
    r = C.rank_of(sq)
    file_char = chr(ord('a') + f)
    if one_based:
        return f"{file_char}{r+1}"
    return f"{file_char}{r}"


def _coord_to_sq(coord: str) -> int:
    if not coord or len(coord) < 2:
        raise ValueError("bad coord")
    file_char = coord[0].lower()
    if file_char < 'a' or file_char > 'i':
        raise ValueError("bad file")
    f = ord(file_char) - ord('a')
    rank_str = coord[1:]
    if not rank_str.isdigit():
        raise ValueError("bad rank")
    rank_val = int(rank_str)
    # accept 0-9 (zero-based) or 1-10 (one-based)
    if 0 <= rank_val <= 9:
        r = rank_val
    elif 1 <= rank_val <= 10:
        r = rank_val - 1
    else:
        raise ValueError("rank out of range")
    if not (0 <= f < C.FILES and 0 <= r < C.RANKS):
        raise ValueError("coord out of bounds")
    return C.index_of(f, r)



class CreateGameRequest(BaseModel):
    squares: Optional[List[int]] = None
    side_to_move: Optional[int] = None  # 1=RED, -1=BLACK


class MoveBody(BaseModel):
    from_sq: Optional[int] = None
    to_sq: Optional[int] = None
    move_id: Optional[int] = None  # 32-bit move code


def _serialize_state(game_id: str, s: GameState) -> dict:
    legal = s.generate_legal_moves()
    legal_moves = []
    for mv in legal:
        legal_moves.append({
            "from": mv.from_sq,
            "to": mv.to_sq,
            "from_coord": _sq_to_coord(mv.from_sq),
            "to_coord": _sq_to_coord(mv.to_sq),
            "move_id": int(mv),
        })
    return {
        "game_id": game_id,
        "squares": list(s.board),
        "side_to_move": s.side_to_move,
        "in_check": s.is_in_check(s.side_to_move),
        "legal_moves": legal_moves,
        "threefold": s.threefold_repetition(),
        "result": s.adjudicate_result(),
        "zkey": f"0x{s.zkey & ((1<<64)-1):016x}",
    }


@app.post("/api/games")
def create_game(req: CreateGameRequest):
    gid = str(uuid.uuid4())
    if req.squares:
        if len(req.squares) != 90:
            raise HTTPException(status_code=400, detail="squares must be length 90")
        side = req.side_to_move if req.side_to_move in (C.RED, C.BLACK) else C.RED
        s = GameState(board=list(req.squares), side_to_move=side)
    else:
        s = GameState()
        s.setup_starting_position()
    games[gid] = s
    return _serialize_state(gid, s)


@app.get("/api/games/{game_id}")
def get_game(game_id: str):
    s = games.get(game_id)
    if not s:
        raise HTTPException(status_code=404, detail="game not found")
    return _serialize_state(game_id, s)


@app.get("/api/games/{game_id}/legal-moves")
def legal_moves(game_id: str, from_sq: Optional[int] = Query(default=None)):
    s = games.get(game_id)
    if not s:
        raise HTTPException(status_code=404, detail="game not found")
    res = []
    for mv in s.generate_legal_moves():
        if from_sq is None or mv.from_sq == from_sq:
            res.append({
                "from": mv.from_sq,
                "to": mv.to_sq,
                "from_coord": _sq_to_coord(mv.from_sq),
                "to_coord": _sq_to_coord(mv.to_sq),
                "move_id": int(mv),
            })
    return {"moves": res}


@app.get("/api/games/{game_id}/policy-mask")
def policy_mask(game_id: str):
    s = games.get(game_id)
    if not s:
        raise HTTPException(status_code=404, detail="game not found")
    mask = legal_move_mask(s)
    return {"mask": mask}


@app.post("/api/games/{game_id}/move")
def make_move(game_id: str, body: MoveBody):
    s = games.get(game_id)
    if not s:
        raise HTTPException(status_code=404, detail="game not found")
    mv_obj: Optional[Move] = None
    legal = s.generate_legal_moves()
    if body.move_id is not None:
        for cand in legal:
            if int(cand) == body.move_id:
                mv_obj = cand
                break
    elif body.from_sq is not None and body.to_sq is not None:
        for cand in legal:
            if cand.from_sq == body.from_sq and cand.to_sq == body.to_sq:
                mv_obj = cand
                break
    if mv_obj is None:
        raise HTTPException(status_code=400, detail="illegal or missing move")
    s.apply_move(mv_obj)
    return _serialize_state(game_id, s)


@app.get("/api/convert/moveid-to-coord")
def convert_moveid_to_coord(move_id: int):
    # Decode using bit layout knowledge from xq.move.Move
    from_sq = (move_id >> 0) & ((1 << 7) - 1)
    to_sq = (move_id >> 7) & ((1 << 7) - 1)
    return {
        "from": from_sq,
        "to": to_sq,
        "from_coord": _sq_to_coord(from_sq),
        "to_coord": _sq_to_coord(to_sq),
    }


@app.get("/api/convert/coord-to-moveid")
def convert_coord_to_moveid(game_id: str, from_coord: str, to_coord: str):
    s = games.get(game_id)
    if not s:
        raise HTTPException(status_code=404, detail="game not found")
    try:
        from_sq = _coord_to_sq(from_coord)
        to_sq = _coord_to_sq(to_coord)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    for cand in s.generate_legal_moves():
        if cand.from_sq == from_sq and cand.to_sq == to_sq:
            return {"move_id": int(cand), "from": from_sq, "to": to_sq}
    raise HTTPException(status_code=400, detail="no legal move matches the given coordinates")


class HumanAiBody(BaseModel):
    # human move (one of the forms)
    move_id: Optional[int] = None
    from_sq: Optional[int] = None
    to_sq: Optional[int] = None
    from_coord: Optional[str] = None
    to_coord: Optional[str] = None
    # engine options
    engine: str = "ab"  # ab | mcts | mcts_nn
    depth: int = 3
    sims: int = 100
    tau: float = 1.0
    model_path: Optional[str] = None
    time_ms: Optional[int] = None


@app.post("/api/games/{game_id}/human-ai")
def human_ai(game_id: str, body: HumanAiBody):
    s = games.get(game_id)
    if not s:
        raise HTTPException(status_code=404, detail="game not found")
    # Find and apply human move
    mv_obj: Optional[Move] = None
    legal = s.generate_legal_moves()
    if body.move_id is not None:
        for cand in legal:
            if int(cand) == body.move_id:
                mv_obj = cand
                break
    elif body.from_sq is not None and body.to_sq is not None:
        for cand in legal:
            if cand.from_sq == body.from_sq and cand.to_sq == body.to_sq:
                mv_obj = cand
                break
    elif body.from_coord and body.to_coord:
        try:
            from_sq = _coord_to_sq(body.from_coord)
            to_sq = _coord_to_sq(body.to_coord)
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        for cand in legal:
            if cand.from_sq == from_sq and cand.to_sq == to_sq:
                mv_obj = cand
                break
    if mv_obj is None:
        raise HTTPException(status_code=400, detail="illegal or missing human move")
    s.apply_move(mv_obj)
    human_move = {"from": mv_obj.from_sq, "to": mv_obj.to_sq, "from_coord": _sq_to_coord(mv_obj.from_sq), "to_coord": _sq_to_coord(mv_obj.to_sq), "move_id": int(mv_obj)}

    # Compute AI move
    ai_move_obj: Optional[Move] = None
    ai_score = None
    if body.engine == "ab":
        ai_move_obj, ai_score = alphabeta_search(s, body.depth)
    elif body.engine == "mcts" or body.engine == "mcts_nn":
        def policy_fn(state: GameState):
            mask = legal_move_mask(state)
            legal_count = sum(1 for x in mask if x > 0)
            p = [0.0] * (C.NUM_SQUARES * C.NUM_SQUARES)
            if legal_count > 0:
                w = 1.0 / legal_count
                for i, v in enumerate(mask):
                    if v > 0:
                        p[i] = w
            score = _simple_material_eval(state)
            pov = score if state.side_to_move == C.RED else -score
            val = math.tanh(pov / 2000.0)
            return p, float(val)
        # Optionally use NN when engine=mcts_nn
        if body.engine == "mcts_nn":
            global _loaded_model, _model_path_cache, _model_type_cache
            model_path = body.model_path or _model_path_cache
            if _loaded_model is None or model_path != _model_path_cache:
                _loaded_model, _model_type_cache = _load_model(model_path)
                _model_path_cache = model_path
            
            if _loaded_model is not None:
                from xq.nn import state_to_tensor  # type: ignore
                import torch  # type: ignore
                def policy_fn(state: GameState):  # type: ignore
                    with torch.no_grad():
                        network_version = _model_type_cache if _model_type_cache in ("v3", "v4") else "legacy"
                        x = state_to_tensor(state, network_version=network_version).unsqueeze(0)
                        logits, v = _loaded_model(x)
                        policy = torch.softmax(logits[0], dim=-1).tolist()
                        return policy, float(v.item())
        mcts = MCTS()
        root = mcts.run(s, policy_fn, num_simulations=body.sims, time_limit_s=(body.time_ms/1000.0 if body.time_ms else None))
        probs = mcts.action_probs(root, tau=body.tau)
        if probs:
            best_idx = max(probs.items(), key=lambda kv: kv[1])[0]
            ai_move_obj = root.moves.get(best_idx)
    else:
        raise HTTPException(status_code=400, detail="unknown engine; use 'ab' or 'mcts' or 'mcts_nn'")

    if ai_move_obj is not None:
        s.apply_move(ai_move_obj)
    ai_move = None if ai_move_obj is None else {"from": ai_move_obj.from_sq, "to": ai_move_obj.to_sq, "from_coord": _sq_to_coord(ai_move_obj.from_sq), "to_coord": _sq_to_coord(ai_move_obj.to_sq), "move_id": int(ai_move_obj), "score": ai_score}
    state = _serialize_state(game_id, s)
    return {"human": human_move, "ai": ai_move, "state": state}


@app.get("/api/model/framework")
def get_model_framework():
    """Return information about the currently loaded model framework."""
    global _loaded_model, _model_path_cache, _model_type_cache
    return {
        "loaded": _loaded_model is not None,
        "path": _model_path_cache,
        "framework": _model_type_cache if _loaded_model is not None else None
    }


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/model/info")
def model_info(model_path: str = "models/v4/latest.pt", offset: int = 0, limit: int = 20):
    import os
    if not os.path.exists(model_path):
        raise HTTPException(status_code=404, detail="Model file not found")
    
    try:
        from xq.model_io import load_checkpoint

        checkpoint = load_checkpoint(model_path, "cpu")
        model = checkpoint.model
        network_version = checkpoint.network_version
        model_config = checkpoint.model_config
        default_channels = 20 if network_version == "v4" else (18 if network_version == "v3" else 15)
        in_channels = int(model_config.get("in_channels", default_channels))
        channels = int(model_config.get("channels", 64))
        num_blocks = int(model_config.get("num_blocks", 3))
        policy_channels = int(model_config.get("policy_channels", 32))
        policy_hidden = model_config.get("policy_hidden")
        
        # Get model structure
        structure = []
        for name, module in model.named_modules():
            if name:  # skip root
                structure.append({
                    "name": name,
                    "type": type(module).__name__
                })
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        # Get layer details
        layers = []
        for name, param in model.named_parameters():
            layers.append({
                "name": name,
                "shape": list(param.shape),
                "dtype": str(param.dtype),
                "requires_grad": param.requires_grad,
                "num_params": param.numel()
            })
        
        # File info
        file_size = os.path.getsize(model_path)
        file_size_mb = file_size / (1024 * 1024)
        
        # Build topology graph
        topology = {
            "nodes": [],
            "edges": []
        }
        
        # Add input node
        topology["nodes"].append({"id": "input", "label": f"Input\n[{in_channels},10,9]", "type": "input"})
        
        # Add stem
        topology["nodes"].append({"id": "stem", "label": f"Stem Conv\n{channels} channels", "type": "conv"})
        topology["edges"].append({"from": "input", "to": "stem"})
        
        # Add residual blocks
        prev = "stem"
        for i in range(num_blocks):
            block_id = f"block{i}"
            topology["nodes"].append({"id": block_id, "label": f"ResBlock {i+1}\n{channels} channels", "type": "residual"})
            topology["edges"].append({"from": prev, "to": block_id})
            prev = block_id
        
        # Policy head
        topology["nodes"].append({"id": "p_conv", "label": f"Policy Conv\n{policy_channels} channels", "type": "conv"})
        topology["edges"].append({"from": prev, "to": "p_conv"})
        policy_prev = "p_conv"
        if policy_hidden is not None:
            topology["nodes"].append({"id": "p_hidden", "label": f"Policy Hidden\n{policy_hidden}", "type": "dense"})
            topology["edges"].append({"from": policy_prev, "to": "p_hidden"})
            policy_prev = "p_hidden"
        topology["nodes"].append({"id": "policy_out", "label": "Policy Output\n[8100]", "type": "output"})
        topology["edges"].append({"from": policy_prev, "to": "policy_out"})
        
        # Value head
        topology["nodes"].append({"id": "v_conv", "label": "Value Conv\n32 channels", "type": "conv"})
        topology["edges"].append({"from": prev, "to": "v_conv"})
        topology["nodes"].append({"id": "v_fc1", "label": "Value FC1\n128", "type": "dense"})
        topology["edges"].append({"from": "v_conv", "to": "v_fc1"})
        topology["nodes"].append({"id": "v_fc2", "label": "Value FC2\n1", "type": "dense"})
        topology["edges"].append({"from": "v_fc1", "to": "v_fc2"})
        topology["nodes"].append({"id": "value_out", "label": "Value Output\n[1]", "type": "output"})
        topology["edges"].append({"from": "v_fc2", "to": "value_out"})
        
        return {
            "model_path": model_path,
            "file_size_mb": round(file_size_mb, 2),
            "network_version": network_version,
            "generation": checkpoint.generation,
            "architecture": {
                "in_channels": in_channels,
                "channels": channels,
                "num_blocks": num_blocks,
                "policy_channels": policy_channels,
                "policy_hidden": policy_hidden,
                "policy_output": 8100,
                "value_output": 1
            },
            "parameters": {
                "total": total_params,
                "trainable": trainable_params
            },
            "structure": {
                "items": structure[offset:offset+limit],
                "total": len(structure),
                "offset": offset,
                "limit": limit
            },
            "layers": layers,
            "topology": topology
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/model/list")
def list_models():
    import os
    import glob
    
    models_dir = "models"
    if not os.path.exists(models_dir):
        return {"models": []}
    
    models = []
    for path in glob.glob(os.path.join(models_dir, "**", "*.pt"), recursive=True):
        file_size = os.path.getsize(path)
        file_size_mb = file_size / (1024 * 1024)
        models.append({
            "path": path,
            "name": os.path.basename(path),
            "size_mb": round(file_size_mb, 2),
            "modified": os.path.getmtime(path)
        })
    
    models.sort(key=lambda x: x["modified"], reverse=True)
    return {"models": models}


# Training Loop Management
class TrainLoopBody(BaseModel):
    games_per_batch: int = Field(default=32, gt=0)
    sims_per_move: int = Field(default=100, ge=0)
    max_moves: int = Field(default=150, gt=0)
    tau_moves: int = Field(default=30, ge=0)
    tau_start: float = Field(default=1.0, ge=0.0)
    tau_final: float = Field(default=0.25, ge=0.0)
    selfplay_workers: int = Field(default=6, gt=0)
    selfplay_backend: Literal["auto", "process", "thread"] = "auto"
    inference_batch_size: int = Field(default=8, gt=0)
    inference_wait_ms: float = Field(default=1.0, ge=0.0)
    inference_request_timeout_s: float = Field(default=30.0, gt=0.0)
    worker_shutdown_timeout_s: float = Field(default=10.0, gt=0.0)
    train_epochs: int = Field(default=1, gt=0)
    train_batch_size: int = Field(default=128, gt=0)
    train_lr: float = Field(default=3e-4, gt=0.0)
    train_min_lr: float = Field(default=3e-5, ge=0.0)
    train_weight_decay: float = Field(default=1e-4, ge=0.0)
    train_warmup_steps: int = Field(default=500, ge=0)
    train_decay_steps: int = Field(default=20000, gt=0)
    gradient_clip_norm: float = Field(default=1.0, gt=0.0)
    validation_fraction: float = Field(default=0.10, ge=0.0, lt=1.0)
    validation_seed: int = 20260812
    allow_legacy_validation: bool = False
    early_stopping_patience: int = Field(default=3, gt=0)
    early_stopping_min_delta: float = Field(default=1e-3, ge=0.0)
    max_iterations: int = Field(default=100, gt=0)
    network_version: Literal["v4", "v3", "legacy"] = "v4"
    model_path: str = "models/v4_1/latest.pt"
    data_dir: str = "data/selfplay_v4_1"
    bootstrap_model_path: Optional[str] = "models/v4/latest.pt"
    use_nn: bool = True
    replay_window_files: int = Field(default=50, gt=0)
    replay_max_samples: int = Field(default=80000, gt=0)
    replay_max_positions_per_game: int = Field(default=64, gt=0)
    decisive_replay_fraction: float = Field(default=0.40, ge=0.0, le=1.0)
    repetition_replay_fraction: float = Field(default=0.30, ge=0.0, le=1.0)
    move_limit_replay_fraction: float = Field(default=0.15, ge=0.0, le=1.0)
    other_draw_replay_fraction: float = Field(default=0.15, ge=0.0, le=1.0)
    move_limit_value_weight: float = Field(default=0.05, ge=0.0, le=1.0)
    mirror_probability: float = Field(default=0.50, ge=0.0, le=1.0)
    arena_games: Optional[int] = Field(default=None, ge=0)
    arena_sims: int = Field(default=100, gt=0)
    arena_interval_batches: int = Field(default=4, gt=0)
    arena_workers: int = Field(default=6, gt=0)
    arena_seed: int = 20260812
    arena_openings_path: Optional[str] = None
    arena_checkpoints: Tuple[int, ...] = (16, 32, 96)
    arena_accept_thresholds: Tuple[float, ...] = (0.65, 0.60, 0.55)
    arena_reject_thresholds: Tuple[float, ...] = (0.35, 0.40, 0.55)
    arena_confidence_z: float = Field(default=1.6448536269514722, gt=0.0)
    promotion_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    warmup_generations: int = Field(default=0, ge=0)
    generation_dir: str = "models/v4_1/generations"
    arena_history_path: str = "models/v4_1/arena_history.jsonl"
    run_manifest_path: str = "models/v4_1/run_manifest.json"
    rejected_dir: str = "models/v4_1/rejected"
    device: str = "cuda"

    def to_train_loop_config(self):
        """Build the canonical dataclass without duplicating a field mapping."""
        from xq.train_loop import TrainLoopConfig, resolve_arena_games

        values = self.model_dump()
        values["arena_games"] = resolve_arena_games(
            self.network_version,
            self.arena_games,
        )
        return TrainLoopConfig(**values)

    @model_validator(mode="after")
    def validate_train_loop_configuration(self):
        from xq.train_loop import validate_train_loop_config

        validate_train_loop_config(self.to_train_loop_config())
        return self


@app.post("/api/train/start")
def start_training(body: TrainLoopBody):
    global _training_thread
    from xq.train_loop import (
        get_status,
        prepare_train_loop,
        run_train_loop,
    )

    config = body.to_train_loop_config()

    def callback(msg: str):
        print(f"[TrainLoop] {msg}")

    def run_reserved_training() -> None:
        run_train_loop(config, callback, preinitialized=True)

    with _training_lock:
        status = get_status()
        if status.running or (_training_thread is not None and _training_thread.is_alive()):
            raise HTTPException(status_code=400, detail="Training already running")
        # Reserve synchronously before publishing the thread. This closes the
        # double-start and immediate-stop race in the previous API path.
        prepare_train_loop(config)
        thread = threading.Thread(
            target=run_reserved_training,
            name="alphachess-train-loop",
            daemon=True,
        )
        _training_thread = thread
        try:
            thread.start()
        except BaseException:
            status.running = False
            status.phase = "error"
            raise

    response_config = body.model_dump()
    response_config["arena_games"] = config.arena_games
    return {"status": "started", "config": response_config}


@app.post("/api/train/stop")
def stop_training():
    from xq.train_loop import request_stop, get_status

    with _training_lock:
        status = get_status()
        thread_alive = _training_thread is not None and _training_thread.is_alive()
        if not status.running and not thread_alive:
            return {"status": "not_running"}
        request_stop()
        return {"status": "stop_requested"}


@app.on_event("shutdown")
def stop_training_on_shutdown() -> None:
    """Give the exact training thread time to clean up owned child actors."""
    from xq.train_loop import request_stop

    with _training_lock:
        thread = _training_thread
        if thread is None or not thread.is_alive():
            return
        request_stop()
    thread.join(timeout=15.0)


@app.get("/api/train/status")
def training_status():
    from xq.train_loop import get_status
    
    status = get_status()
    return status.to_dict()


@app.post("/api/games/{game_id}/undo")
def undo(game_id: str):
    s = games.get(game_id)
    if not s:
        raise HTTPException(status_code=404, detail="game not found")
    if not s.undo_stack:
        raise HTTPException(status_code=400, detail="no move to undo")
    s.undo_move()
    return _serialize_state(game_id, s)


@app.get("/api/games/{game_id}/best-move")
def best_move(game_id: str, engine: str = "ab", depth: int = 3, sims: int = 100, tau: float = 1.0, model_path: Optional[str] = None, time_ms: Optional[int] = None):
    s = games.get(game_id)
    if not s:
        raise HTTPException(status_code=404, detail="game not found")
    if engine == "ab":
        mv, score = alphabeta_search(s, depth)
        if mv is None:
            return {"best": None, "score": score}
        return {"best": {"from": mv.from_sq, "to": mv.to_sq, "move_id": int(mv)}, "score": score}
    elif engine == "mcts":
        # minimal policy fn: uniform over legal + simple value
        def policy_fn(state: GameState):
            mask = legal_move_mask(state)
            legal_count = sum(1 for x in mask if x > 0)
            p = [0.0] * (C.NUM_SQUARES * C.NUM_SQUARES)
            if legal_count > 0:
                w = 1.0 / legal_count
                for i, v in enumerate(mask):
                    if v > 0:
                        p[i] = w
            # simple value from material
            score = _simple_material_eval(state)
            pov = score if state.side_to_move == C.RED else -score
            val = math.tanh(pov / 2000.0)
            return p, float(val)

        mcts = MCTS()
        root = mcts.run(s, policy_fn, num_simulations=sims, time_limit_s=(time_ms/1000.0 if time_ms else None))
        probs = mcts.action_probs(root, tau=tau)
        # choose action by max prob
        if not probs:
            return {"best": None, "score": None, "pi": {}}
        best_idx = max(probs.items(), key=lambda kv: kv[1])[0]
        mv = root.moves.get(best_idx)
        return {
            "best": (None if mv is None else {"from": mv.from_sq, "to": mv.to_sq, "move_id": int(mv)}),
            "pi": {str(k): v for k, v in probs.items()},
        }
    elif engine == "mcts_nn":
        # Load model lazily
        global _loaded_model, _model_path_cache, _model_type_cache
        if model_path is None:
            model_path = _model_path_cache
        if _loaded_model is None or model_path != _model_path_cache:
            _loaded_model, _model_type_cache = _load_model(model_path)
            _model_path_cache = model_path

        def policy_fn(state: GameState):
            if _loaded_model is None:
                # fallback to uniform + simple value
                mask = legal_move_mask(state)
                legal_count = sum(1 for x in mask if x > 0)
                p = [0.0] * (C.NUM_SQUARES * C.NUM_SQUARES)
                if legal_count > 0:
                    w = 1.0 / legal_count
                    for i, v in enumerate(mask):
                        if v > 0:
                            p[i] = w
                score = _simple_material_eval(state)
                pov = score if state.side_to_move == C.RED else -score
                val = math.tanh(pov / 2000.0)
                return p, float(val)
            from xq.nn import state_to_tensor
            import torch
            with torch.no_grad():
                network_version = _model_type_cache if _model_type_cache in ("v3", "v4") else "legacy"
                x = state_to_tensor(state, network_version=network_version).unsqueeze(0)
                logits, v = _loaded_model(x)
                policy = torch.softmax(logits[0], dim=-1).tolist()
                return policy, float(v.item())

        mcts = MCTS()
        root = mcts.run(s, policy_fn, num_simulations=sims, time_limit_s=(time_ms/1000.0 if time_ms else None))
        probs = mcts.action_probs(root, tau=tau)
        if not probs:
            return {"best": None, "score": None, "pi": {}}
        best_idx = max(probs.items(), key=lambda kv: kv[1])[0]
        mv = root.moves.get(best_idx)
        return {
            "best": (None if mv is None else {"from": mv.from_sq, "to": mv.to_sq, "move_id": int(mv)}),
            "pi": {str(k): v for k, v in probs.items()},
        }
    else:
        raise HTTPException(status_code=400, detail="unknown engine; use 'ab' or 'mcts'")


def _simple_material_eval(state: GameState) -> int:
    weights = {
        C.PT_PAWN: 100,
        C.PT_CANNON: 450,
        C.PT_KNIGHT: 450,
        C.PT_BISHOP: 250,
        C.PT_ADVISOR: 250,
        C.PT_ROOK: 900,
        C.PT_KING: 10000,
    }
    red = 0
    black = 0
    for p in state.board:
        if p == 0:
            continue
        v = weights[C.piece_type(p)]
        if p > 0:
            red += v
        else:
            black += v
    return red - black


# 启动： uvicorn api.server:app --reload


# Self-play endpoint (single game; may take time)
class SelfPlayBody(BaseModel):
    engine: str = "mcts"  # "mcts" or "mcts_nn"
    device: str = "auto"
    network_version: str = "v4"
    sims: int = 100
    max_moves: int = 150
    tau_moves: int = 30
    tau_start: float = 1.0
    tau_final: float = 0.25
    model_path: Optional[str] = None
    compact: bool = True  # if true, omit planes and pi in records


@app.post("/api/selfplay")
def selfplay(body: SelfPlayBody):
    from xq.selfplay import SelfPlayConfig, self_play_game

    cfg = SelfPlayConfig(
        engine=body.engine,
        device=body.device,
        network_version=body.network_version,
        sims=body.sims,
        max_moves=body.max_moves,
        tau_moves=body.tau_moves,
        tau_start=body.tau_start,
        tau_final=body.tau_final,
        model_path=body.model_path,
        store_planes=(not body.compact),
        store_pi=(not body.compact),
    )
    game = self_play_game(cfg)
    return game


# ============================================================
# Arena / ELO Evaluation Endpoints
# ============================================================

class ArenaBody(BaseModel):
    engine_a: str = "random"
    engine_b: str = "random"
    model_a: Optional[str] = None
    model_b: Optional[str] = None
    params_a: Optional[Dict] = None
    params_b: Optional[Dict] = None
    n_games: int = 10

@app.post("/api/arena/run")
def run_arena(body: ArenaBody):
    """Run arena evaluation between two engines."""
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    
    try:
        from scripts.arena import arena
        
        results = arena(
            engine_a=body.engine_a,
            engine_b=body.engine_b,
            model_a=body.model_a,
            model_b=body.model_b,
            params_a=body.params_a or {},
            params_b=body.params_b or {},
            n_games=body.n_games,
            verbose=False
        )
        
        return results
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

