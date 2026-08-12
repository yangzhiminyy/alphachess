from __future__ import annotations

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from scripts.arena import (
    DEFAULT_OPENING_SUITE,
    GateCheckpoint,
    Opening,
    OpeningSuite,
    arena,
    build_paired_game_schedule,
    create_policy_func,
    evaluate_sequential_gate,
    opening_state,
    sequential_arena,
    validate_opening_suite,
)
from xq import GameState, constants as C
from xq.mcts import MCTS
from xq.policy import move_index


class RootNoiseTests(unittest.TestCase):
    @staticmethod
    def _uniform_policy(state):
        return {
            move_index(move.from_sq, move.to_sq): 1.0
            for move in state.generate_legal_moves()
        }, 0.0

    def test_mcts_root_noise_remains_enabled_by_default(self):
        state = GameState()
        state.setup_starting_position()
        with patch("xq.mcts._sample_dirichlet", side_effect=lambda count, _alpha: [1 / count] * count) as sampler:
            MCTS().run(state, self._uniform_policy, num_simulations=0)
        sampler.assert_called_once()

    def test_mcts_can_explicitly_disable_root_noise(self):
        state = GameState()
        state.setup_starting_position()
        with patch("xq.mcts._sample_dirichlet") as sampler:
            MCTS().run(
                state,
                self._uniform_policy,
                num_simulations=0,
                add_root_noise=False,
            )
        sampler.assert_not_called()

    def test_arena_mcts_policy_uses_no_noise_and_zero_temperature(self):
        state = GameState()
        state.setup_starting_position()
        move = state.generate_legal_moves()[0]
        action = move_index(move.from_sq, move.to_sq)
        root = SimpleNamespace(moves={action: move})
        with (
            patch("xq.mcts.MCTS.run", return_value=root) as run,
            patch("xq.mcts.MCTS.action_probs", return_value={action: 1.0}) as action_probs,
        ):
            policy = create_policy_func("mcts", None, {"sims": 7})
            self.assertEqual(policy(state), move)
        self.assertFalse(run.call_args.kwargs["add_root_noise"])
        self.assertEqual(run.call_args.kwargs["num_simulations"], 7)
        self.assertEqual(action_probs.call_args.kwargs["tau"], 0.0)


class OpeningSuiteTests(unittest.TestCase):
    def test_default_suite_is_versioned_unique_and_legal(self):
        self.assertEqual(DEFAULT_OPENING_SUITE.version, "shallow-legal-v1")
        self.assertEqual(len(DEFAULT_OPENING_SUITE.openings), 48)
        validate_opening_suite(DEFAULT_OPENING_SUITE)
        self.assertEqual(
            len({opening.opening_id for opening in DEFAULT_OPENING_SUITE.openings}),
            48,
        )

    def test_illegal_opening_reports_id_and_ply(self):
        opening = Opening("bad-opening", ((0, 89),))
        with self.assertRaisesRegex(ValueError, "bad-opening.*ply 1"):
            opening_state(opening)

    def test_duplicate_opening_ids_are_rejected(self):
        suite = OpeningSuite("duplicate-v1", (Opening("same"), Opening("same")))
        with self.assertRaisesRegex(ValueError, "duplicate opening id"):
            validate_opening_suite(suite)

    def test_schedule_pairs_each_opening_with_swapped_colors_and_stable_seeds(self):
        suite = OpeningSuite("test-v1", (Opening("first"), Opening("second")))
        first = build_paired_game_schedule(4, suite, seed=91)
        second = build_paired_game_schedule(4, suite, seed=91)
        self.assertEqual(first, second)
        self.assertEqual([spec.opening.opening_id for spec in first], ["first", "first", "second", "second"])
        self.assertEqual([spec.a_color for spec in first], [C.RED, C.BLACK, C.RED, C.BLACK])
        self.assertEqual([spec.seed for spec in first], [91, 92, 93, 94])
        self.assertTrue(all(spec.paired for spec in first))


class ParallelArenaTests(unittest.TestCase):
    def test_parallel_games_have_stable_order_pairing_and_audit_metadata(self):
        suite = OpeningSuite("empty-v1", (Opening("start"),))
        result = arena(
            "random",
            "random",
            n_games=4,
            workers=4,
            opening_suite=suite,
            seed=100,
            max_moves=1,
            strict=True,
        )
        self.assertEqual((result["wins"], result["draws"], result["losses"]), (0, 4, 0))
        self.assertEqual(result["scores"], [0.5] * 4)
        self.assertEqual([game["game_number"] for game in result["games"]], [1, 2, 3, 4])
        self.assertEqual([game["red"] for game in result["games"]], ["A", "B", "A", "B"])
        self.assertEqual([game["seed"] for game in result["games"]], [100, 101, 102, 103])
        for game in result["games"]:
            self.assertEqual(game["opening_id"], "start")
            self.assertEqual(game["opening_suite_version"], "empty-v1")
            self.assertEqual(game["result_cause"], "move_limit")
            self.assertEqual(game["plies"], 1)
            self.assertEqual(game["moves"], 1)
            self.assertEqual(game["fallbacks"], 0)
            self.assertGreaterEqual(game["duration_seconds"], 0.0)

    def test_odd_legacy_game_count_is_preserved_and_marked_unpaired(self):
        suite = OpeningSuite("empty-v1", (Opening("start"),))
        schedule = build_paired_game_schedule(3, suite, seed=7)
        self.assertEqual(len(schedule), 3)
        self.assertTrue(schedule[0].paired)
        self.assertTrue(schedule[1].paired)
        self.assertFalse(schedule[2].paired)


class SequentialGateTests(unittest.TestCase):
    def test_early_accept_and_reject(self):
        accepted = evaluate_sequential_gate(([1.0] * 11) + ([0.0] * 5))
        rejected = evaluate_sequential_gate(([1.0] * 5) + ([0.0] * 11))
        self.assertEqual((accepted["decision"], accepted["deciding_checkpoint"]), ("promote", 16))
        self.assertEqual((rejected["decision"], rejected["deciding_checkpoint"]), ("reject", 16))

    def test_inconclusive_prefix_requests_next_checkpoint(self):
        result = evaluate_sequential_gate([0.5] * 16)
        self.assertEqual(result["decision"], "continue")
        self.assertEqual(result["next_checkpoint"], 32)

    def test_final_promotion_requires_score_and_lower_bound(self):
        low_variance = [0.5] * 96
        for index in range(0, 80, 8):
            low_variance[index] = 1.0
        promoted = evaluate_sequential_gate(low_variance)
        self.assertEqual(promoted["decision"], "promote")
        self.assertEqual(promoted["deciding_checkpoint"], 96)
        self.assertGreater(
            promoted["evaluated_checkpoints"][-1]["lower_confidence_bound"],
            0.5,
        )

        high_variance = [1.0, 0.0] * 16
        high_variance.extend(([1.0] * 37) + ([0.0] * 27))
        rejected = evaluate_sequential_gate(high_variance)
        self.assertGreaterEqual(rejected["evaluated_checkpoints"][-1]["score"], 0.55)
        self.assertLessEqual(
            rejected["evaluated_checkpoints"][-1]["lower_confidence_bound"],
            0.5,
        )
        self.assertEqual(rejected["decision"], "reject")
        self.assertEqual(rejected["reason"], "final_evidence_insufficient")

    def test_sequential_arena_does_not_schedule_later_games_after_early_accept(self):
        suite = OpeningSuite("test-v1", (Opening("start"),))
        schedule = (
            GateCheckpoint(2, accept_score=0.75, reject_score=0.25),
            GateCheckpoint(4, accept_score=0.60, reject_score=0.40),
        )
        fake_runner = unittest.mock.MagicMock()
        fake_runner.specs = list(range(4))
        fake_runner.run_specs.return_value = [
            {"game_number": 1, "score_a": 1.0},
            {"game_number": 2, "score_a": 1.0},
        ]
        snapshots = []
        with patch("scripts.arena._ArenaRunner", return_value=fake_runner):
            result = sequential_arena(
                "random",
                "random",
                schedule=schedule,
                opening_suite=suite,
                checkpoint_callback=snapshots.append,
            )
        fake_runner.run_specs.assert_called_once_with([0, 1])
        fake_runner.close.assert_called_once()
        self.assertEqual(len(snapshots), 1)
        self.assertEqual(snapshots[0]["n_games"], 2)
        self.assertEqual(snapshots[0]["gate"]["decision"], "promote")
        self.assertEqual(result["decision"], "promote")
        self.assertEqual(result["n_games"], 2)

    def test_checkpoint_callback_receives_each_cumulative_json_snapshot(self):
        suite = OpeningSuite("test-v1", (Opening("start"),))
        schedule = (
            GateCheckpoint(2, accept_score=0.75, reject_score=0.25),
            GateCheckpoint(4, accept_score=0.75, reject_score=0.25),
        )
        fake_runner = unittest.mock.MagicMock()
        fake_runner.specs = list(range(4))
        fake_runner.run_specs.side_effect = [
            [
                {"game_number": 1, "score_a": 0.5},
                {"game_number": 2, "score_a": 0.5},
            ],
            [
                {"game_number": 3, "score_a": 0.5},
                {"game_number": 4, "score_a": 0.5},
            ],
        ]
        snapshots = []

        def record_snapshot(snapshot):
            json.dumps(snapshot, allow_nan=False)
            snapshots.append(snapshot)

        with patch("scripts.arena._ArenaRunner", return_value=fake_runner):
            result = sequential_arena(
                "random",
                "random",
                schedule=schedule,
                opening_suite=suite,
                checkpoint_callback=record_snapshot,
            )

        self.assertEqual(fake_runner.run_specs.call_count, 2)
        self.assertEqual([snapshot["n_games"] for snapshot in snapshots], [2, 4])
        self.assertEqual([snapshot["gate"]["games"] for snapshot in snapshots], [2, 4])
        self.assertEqual(
            [[game["game_number"] for game in snapshot["games"]] for snapshot in snapshots],
            [[1, 2], [1, 2, 3, 4]],
        )
        self.assertEqual(snapshots[0]["gate"]["decision"], "continue")
        self.assertEqual(snapshots[1]["gate"]["decision"], "reject")
        self.assertEqual(result["n_games"], 4)

    def test_checkpoint_callback_error_propagates_and_closes_runner(self):
        suite = OpeningSuite("test-v1", (Opening("start"),))
        schedule = (
            GateCheckpoint(2, accept_score=0.75, reject_score=0.25),
            GateCheckpoint(4, accept_score=0.75, reject_score=0.25),
        )
        fake_runner = unittest.mock.MagicMock()
        fake_runner.specs = list(range(4))
        fake_runner.run_specs.return_value = [
            {"game_number": 1, "score_a": 0.5},
            {"game_number": 2, "score_a": 0.5},
        ]

        def fail_to_persist(_snapshot):
            raise RuntimeError("persist failed")

        with (
            patch("scripts.arena._ArenaRunner", return_value=fake_runner),
            self.assertRaisesRegex(RuntimeError, "persist failed"),
        ):
            sequential_arena(
                "random",
                "random",
                schedule=schedule,
                opening_suite=suite,
                checkpoint_callback=fail_to_persist,
            )

        fake_runner.run_specs.assert_called_once_with([0, 1])
        fake_runner.close.assert_called_once()

    def test_invalid_checkpoint_schedule_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "positive, even"):
            evaluate_sequential_gate(
                [],
                schedule=(GateCheckpoint(3, accept_score=0.6),),
            )


if __name__ == "__main__":
    unittest.main()
