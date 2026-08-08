## Context

AlphaChess currently has a Xiangqi-specific search/training stack under `xq/` and a game-agnostic stack under `alphazero/`. Both networks define values from the current side-to-move perspective, but the MCTS implementations do not consistently convert those values when moving between parent and child states. The generic CLI scripts were written against an older API, while the API-controlled training loop trains a network without using it for self-play by default.

The existing 8,100-action encoding, 15-plane observations, sparse JSONL policy representation, and legacy model files must remain usable. The change should be educational and testable before introducing distributed actors or a larger orchestration layer.

## Goals / Non-Goals

**Goals:**

- Give both MCTS implementations one explicit value convention and correct PUCT behavior.
- Make the generic self-play and training commands run against the current framework APIs.
- Feed an accepted champion model into subsequent self-play iterations.
- Train from a bounded window of recent data rather than only the newest batch.
- Protect the current champion until a candidate passes a configurable arena gate.
- Add small deterministic tests that expose sign and labeling regressions.

**Non-Goals:**

- Redesigning the 8,100-action policy encoding or network architecture.
- Distributed or multiprocessing self-play and batched GPU inference.
- Full tournament Xiangqi repetition/adjudication changes.
- Backward conversion between legacy and BatchNorm model state dictionaries.
- Production API security, persistence, or job orchestration.

## Decisions

### Use side-to-move values at every state boundary

Policy-value functions and `GameInterface.get_game_result()` return values from the current state's side-to-move perspective. A child therefore stores its own perspective, and a parent evaluates that child as `-child.Q`. The Xiangqi-specific edge backup starts with `-leaf_value` and flips the sign once per earlier edge.

This convention matches negamax and avoids attaching a fixed red/black perspective to generic games. Storing parent-relative values in child nodes was considered, but it makes node reuse and terminal semantics less explicit.

### Expand the generic root explicitly

`GenericMCTS.search()` expands the root once with optional Dirichlet noise, then runs simulations. Descendant expansions never receive noise. Terminal nodes update their own visit/value statistics so their parent can select using `-child.Q`. Visit counts are transformed by the requested temperature only when producing the returned policy.

The existing positional API remains valid; optional `temperature` and `add_root_noise` parameters are additive.

### Keep one JSONL interchange format

Generic self-play writes `planes`, sparse string-keyed `pi`, and `z`, matching legacy data. It accepts the adapter's NumPy observation directly and serializes it with `tolist()`. The game-level `result` remains absolute (`1` red, `-1` black, `0` draw), while every record's `z` is relative to the player recorded at that state.

The generic training command converts JSON records into dense NumPy `(state, policy, value)` samples before invoking `Trainer`. Both flattened `15 x 90` legacy planes and `15 x 10 x 9` generic planes are accepted.

### Extend the existing API training loop rather than add a second orchestrator

The existing `xq.train_loop` remains the API entry point. If no champion exists, the first batch uses the baseline policy and the trained candidate becomes the initial champion. Once a champion exists, it drives MCTS self-play by default.

Training reads a configurable number of recent JSONL files and caps the number of newest samples. A candidate is initialized from the champion, trained, and saved separately. Candidate and champion then play a color-balanced arena; the candidate replaces the champion only when its score reaches the promotion threshold. A rejected candidate remains available for inspection and is not used for later self-play.

This keeps legacy model compatibility and minimizes API churn. Moving the entire API loop to the generic network was considered, but would make existing `latest.pt` checkpoints unusable during this correctness change.

### Fail a training iteration visibly

Training or evaluation exceptions stop the loop and set an error status instead of being swallowed while later iterations continue. Model-loading fallback during bootstrap is reported rather than silently presenting a random/material policy as neural self-play.

## Risks / Trade-offs

- **Arena gating is computationally expensive** → Keep arena game and simulation counts configurable and small by default for local learning.
- **A small arena has high variance** → Expose both game count and threshold; retain rejected candidates for inspection.
- **Recent-file replay can still contain old flawed data** → Default to a bounded recent window and document that trusted training should use data regenerated after the MCTS fix.
- **Legacy and generic networks remain duplicated** → Treat unification as a later change after behavior is covered by tests.
- **The current environment may lack PyTorch/NumPy** → Pure search tests run without them; tensor pipeline tests skip with a clear dependency reason when unavailable.

## Migration Plan

1. Land MCTS fixes and deterministic regression tests.
2. Repair generic scripts while preserving their CLI flags and JSONL output fields.
3. Add replay and promotion options to the training-loop configuration and API request model.
4. Keep existing `models/latest.pt` as the initial champion; newly generated candidates use a sibling candidate filename.
5. If promotion behavior causes trouble, set `arena_games` to zero to promote after training while retaining network-driven self-play and replay.

## Open Questions

None for this change. Compact policy encoding and a fully generic orchestration loop are deferred.
