"""Execute the real shell orchestration with isolated command stubs, never Slurm/models."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class AuditRunnerTests(unittest.TestCase):
    def run_fixture(self, failure=""):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work, binaries, base = root / "work", root / "bin", root / "nanochat"
            for path in (work / "runs", work / "scripts", work / ".venv/bin", binaries):
                path.mkdir(parents=True)
            (work / ".venv/bin/activate").write_text("# isolated environment fixture\n")
            (work / "scripts/exp86_audit.py").write_text("# fixture\n")
            for name in ("audit_exp86_cpu.sh", "audit_exp86_gpu.sh"):
                shutil.copyfile(ROOT / "runs" / name, work / "runs" / name)
            log = root / "commands.jsonl"
            python = binaries / "python"
            python.write_text(f"#!{sys.executable}\n" + '''
import json, os, pathlib, sys
args = sys.argv[1:]
if args[0] == '-c':
    source = args[1]
    sys.argv = ['-c'] + args[2:]
    exec(source)
    raise SystemExit(0)
assert args[:2] == ['-u', '-m'], args
module, rest = args[2], args[3:]
with open(os.environ['AUDIT_TEST_LOG'], 'a') as f:
    f.write(json.dumps([module, *rest]) + '\\n')
failure = os.environ['AUDIT_TEST_FAILURE']
def output():
    return pathlib.Path(rest[rest.index('--output-dir') + 1])
if module == 'scripts.exp86_audit' and rest[0] == 'cpu':
    if failure == 'cpu': raise SystemExit(31)
    folder = output()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'lineage.json').write_text('{}')
    if failure != 'missing_cpu_file': (folder / 'datasets.json').write_text('{}')
elif module == 'scripts.check_flops':
    print('FLOP check fixture')
    if failure == 'flops': raise SystemExit(32)
elif module == 'scripts.exp86_audit' and rest[0] == 'gpu-check':
    if failure == 'gpu_check': raise SystemExit(33)
    folder = output()
    folder.mkdir(parents=True, exist_ok=False)
    (folder / 'specs.json').write_text(json.dumps({
        'parent_spec': 'rl:parent:60', 'final_spec': 'rl:final:70',
        'parent_step': 60, 'tokenizer_sha256': 'fixture'}))
''')
            python.chmod(0o755)
            sacct = binaries / "sacct"
            sacct.write_text("#!/bin/sh\nprintf 'accounting fixture\\n'\n")
            sacct.chmod(0o755)
            # Execute a copied wrapper as Slurm would, with its submit directory.
            spool = root / "slurm_script"
            shutil.copyfile(work / "runs/audit_exp86_gpu.sh", spool)
            env = dict(os.environ, PATH=str(binaries) + os.pathsep + os.environ["PATH"],
                       SLURM_SUBMIT_DIR=str(work), NANOCHAT_BASE_DIR=str(base),
                       AUDIT86_RUN_ID="isolated-audit", AUDIT86_PATH_CHECK_ONLY="0",
                       AUDIT_TEST_LOG=str(log), AUDIT_TEST_FAILURE=failure)
            result = subprocess.run(["bash", str(spool)], env=env, text=True, capture_output=True)
            commands = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
            return result, commands

    def test_one_gpu_request_and_no_nested_slurm_submission(self):
        for name in ("audit_exp86_cpu.sh", "audit_exp86_gpu.sh"):
            source = (ROOT / "runs" / name).read_text()
            self.assertIn("#SBATCH --gres=gpu:1", source)
            self.assertFalse(any(line.strip().startswith("sbatch ") for line in source.splitlines()))
        result, commands = self.run_fixture()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual([(row[0], row[1]) for row in commands], [
            ("scripts.exp86_audit", "cpu"), ("scripts.check_flops", "--depth=12"),
            ("scripts.exp86_audit", "gpu-check"), ("scripts.evaluate", "--model"),
            ("scripts.rl_output_diagnostic", "capture"), ("scripts.evaluate", "--model"),
            ("scripts.rl_output_diagnostic", "capture"), ("scripts.exp86_audit", "analyze")])

    def test_cpu_or_flop_failure_never_reaches_evaluation(self):
        for failure, status in (("cpu", 31), ("flops", 32)):
            with self.subTest(failure=failure):
                result, commands = self.run_fixture(failure)
                self.assertEqual(result.returncode, status, result.stderr)
                self.assertIn("evaluation will not start", result.stderr)
                self.assertFalse(any(row[0] in ("scripts.evaluate", "scripts.rl_output_diagnostic") for row in commands))
                self.assertNotIn(["scripts.exp86_audit", "gpu-check"], [row[:2] for row in commands])

    def test_missing_cpu_evidence_or_gpu_check_failure_never_evaluates(self):
        for failure in ("missing_cpu_file", "gpu_check"):
            with self.subTest(failure=failure):
                result, commands = self.run_fixture(failure)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(any(row[0] in ("scripts.evaluate", "scripts.rl_output_diagnostic") for row in commands))


if __name__ == "__main__":
    unittest.main()
