"""Catch Slurm spool-path regressions before scheduling diagnostic jobs."""

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import unittest


ROOT = Path(__file__).resolve().parents[1]


class DiagnosticRunnerTests(unittest.TestCase):
    def test_copied_wrappers_resolve_submit_directory(self):
        with TemporaryDirectory() as tmp:
            spool = Path(tmp)
            for name in ("diagnose_rl_outputs.sh", "diagnose_rl_rewards.sh"):
                copied = spool / name
                shutil.copyfile(ROOT / "runs" / name, copied)
                process = subprocess.run(["bash", str(copied)], cwd=spool,
                    env={**os.environ, "SLURM_SUBMIT_DIR": str(ROOT),
                         "DIAGNOSTIC_PATH_CHECK_ONLY": "1"},
                    capture_output=True, text=True, check=True)
                self.assertIn(f"Resolved diagnostic repository: {ROOT}", process.stdout)


if __name__ == "__main__":
    unittest.main()
