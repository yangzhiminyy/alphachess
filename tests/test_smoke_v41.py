from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import unittest


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


class IsolatedV41SmokeCliTests(unittest.TestCase):
    def test_cpu_process_smoke_restores_candidate_without_touching_trusted_v4(self):
        command = [
            sys.executable,
            str(REPOSITORY_ROOT / "scripts" / "smoke_v41.py"),
            "--iterations",
            "2",
            "--games",
            "2",
            "--device",
            "cpu",
            "--backend",
            "process",
            "--workers",
            "2",
            "--sims",
            "0",
            "--max-moves",
            "1",
        ]
        completed = subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            capture_output=True,
            text=True,
            timeout=180,
        )
        try:
            payload = json.loads(completed.stdout)
        except json.JSONDecodeError as exc:
            self.fail(
                f"smoke CLI did not emit JSON (exit {completed.returncode}):\n"
                f"stdout:\n{completed.stdout}\nstderr:\n{completed.stderr}"
            )
            raise exc

        self.assertEqual(
            completed.returncode,
            0,
            f"smoke failed:\n{json.dumps(payload, indent=2)}\nstderr:\n{completed.stderr}",
        )
        self.assertTrue(payload["ok"])
        self.assertTrue(all(payload["checks"].values()), payload["checks"])
        self.assertTrue(payload["temporary_workspace"])
        self.assertFalse(payload["workspace_retained"])
        self.assertFalse(payload["workspace_exists_after_cleanup"])
        self.assertEqual(payload["manifest"]["run_count"], 2)
        self.assertEqual(payload["replay"]["completed_games"], 4)
        self.assertEqual(
            [record["resume_reason"] for record in payload["iterations"]],
            ["fresh_candidate", "restored"],
        )
        self.assertEqual(
            [record["candidate"]["candidate_batches"] for record in payload["iterations"]],
            [1, 2],
        )
        self.assertEqual(
            {record["effective_selfplay_backend"] for record in payload["iterations"]},
            {"process"},
        )


if __name__ == "__main__":
    unittest.main()
