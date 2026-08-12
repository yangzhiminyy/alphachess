from __future__ import annotations

import os
import unittest
from dataclasses import fields
from pathlib import Path

from pydantic import ValidationError

from api.server import TrainLoopBody, training_status
import xq.train_loop as train_loop


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class TrainLoopApiContractTests(unittest.TestCase):
    def test_request_and_train_config_fields_cannot_drift(self):
        request_fields = set(TrainLoopBody.model_fields)
        config_fields = {field.name for field in fields(train_loop.TrainLoopConfig)}
        self.assertEqual(request_fields, config_fields)

        body = TrainLoopBody()
        config = body.to_train_loop_config()
        for name in request_fields - {"arena_games"}:
            self.assertEqual(getattr(body, name), getattr(config, name), name)
        self.assertIsNone(body.arena_games)
        self.assertEqual(config.arena_games, 96)

    def test_v41_defaults_are_isolated_from_the_frozen_v4_run(self):
        body = TrainLoopBody()
        self.assertEqual(body.model_path, "models/v4_1/latest.pt")
        self.assertEqual(body.data_dir, "data/selfplay_v4_1")
        self.assertEqual(body.bootstrap_model_path, "models/v4/latest.pt")
        self.assertNotEqual(os.path.normcase(body.model_path), os.path.normcase(body.bootstrap_model_path))
        self.assertEqual(body.generation_dir, "models/v4_1/generations")
        self.assertEqual(body.rejected_dir, "models/v4_1/rejected")
        self.assertEqual(body.run_manifest_path, "models/v4_1/run_manifest.json")
        self.assertEqual(body.device, "cuda")

    def test_invalid_configuration_is_rejected_before_start(self):
        with self.assertRaises(ValidationError):
            TrainLoopBody(selfplay_backend="fork")
        with self.assertRaises(ValidationError):
            TrainLoopBody(train_min_lr=1e-3, train_lr=3e-4)
        with self.assertRaises(ValidationError):
            TrainLoopBody(
                model_path="models/same.pt",
                bootstrap_model_path="models/same.pt",
            )
        with self.assertRaises(ValidationError):
            TrainLoopBody(
                arena_checkpoints=(16, 16, 96),
                arena_accept_thresholds=(0.65, 0.60, 0.55),
                arena_reject_thresholds=(0.35, 0.40, 0.55),
            )

    def test_explicit_arena_disable_is_preserved(self):
        self.assertEqual(TrainLoopBody(arena_games=0).to_train_loop_config().arena_games, 0)

    def test_training_status_endpoint_exposes_v41_observability(self):
        previous = train_loop._global_status
        try:
            train_loop._global_status = train_loop.TrainLoopStatus(
                effective_selfplay_backend="process",
                train_metrics={"policy_loss": 1.2},
                validation_metrics={"policy_loss": 1.4},
                learner_state={"global_step": 7},
                replay_raw_distribution={"decisive": 10},
                replay_sampled_distribution={"decisive": 4},
                arena_decision={"decision": "continue"},
                candidate_batches=3,
            )
            payload = training_status()
        finally:
            train_loop._global_status = previous
        self.assertEqual(payload["effective_selfplay_backend"], "process")
        self.assertEqual(payload["train_metrics"]["policy_loss"], 1.2)
        self.assertEqual(payload["validation_metrics"]["policy_loss"], 1.4)
        self.assertEqual(payload["learner_state"]["global_step"], 7)
        self.assertEqual(payload["replay_sampled_distribution"]["decisive"], 4)
        self.assertEqual(payload["arena_decision"]["decision"], "continue")
        self.assertEqual(payload["candidate_batches"], 3)


class WebAndDocumentationContractTests(unittest.TestCase):
    def test_training_page_contains_every_api_configuration_field(self):
        source = (REPOSITORY_ROOT / "web" / "train.js").read_text(encoding="utf-8")
        config_literal = source.split("const [config, setConfig] = useState({", 1)[1].split("\n\t});", 1)[0]
        for name in TrainLoopBody.model_fields:
            self.assertIn(f"{name}:", config_literal, name)
        self.assertIn("models/v4_1/latest.pt", source)
        self.assertIn("data/selfplay_v4_1", source)
        self.assertIn("effective_selfplay_backend", source)
        self.assertIn("validation_metrics", source)
        self.assertIn("batch_size_histogram", source)
        self.assertIn("arena_decision", source)

    def test_launch_documentation_uses_isolated_v41_paths(self):
        core = (REPOSITORY_ROOT / "docs" / "CORE_TRAINING.md").read_text(encoding="utf-8")
        gpu = (REPOSITORY_ROOT / "docs" / "GPU_TRAINING.md").read_text(encoding="utf-8")
        for source, backend_setting in (
            (core, 'selfplay_backend = "auto"'),
            (gpu, '"selfplay_backend": "auto"'),
        ):
            self.assertIn("models/v4_1/latest.pt", source)
            self.assertIn("data/selfplay_v4_1", source)
            self.assertIn("models/v4/latest.pt", source)
            self.assertIn(backend_setting, source)
        self.assertIn("/api/train/start", core)
        self.assertIn("/api/train/status", core)
        self.assertIn("/api/train/stop", core)


if __name__ == "__main__":
    unittest.main()
