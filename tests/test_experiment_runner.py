"""Run the Bash control flow on a CPU, with no model, network or scheduler calls."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from scripts.sft_token_census import census
from scripts.exp83_feasibility import make_targets
from tests.test_sft_token_census import FixtureTokenizer, make_fixture

ROOT = Path(__file__).resolve().parents[1]

# Stub the resource-intensive commands only. Execute the runner's own inline
# checks against synthetic ledgers with deliberately different RL step counts.
STUB = r'''
import json, os, sys, types
from pathlib import Path
name = Path(sys.argv[0]).name
args = sys.argv[1:]
root = Path(os.environ["NANOCHAT_BASE_DIR"])
if name == "uv":
    sys.exit(0)
if args[0] == "-":
    sys.modules["torch"] = types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 4))
    sys.argv = args
    exec(sys.stdin.read())
    sys.exit(0)
module = args[args.index("-m") + 1]
with (root / "calls").open("a") as stream:
    print(json.dumps([name, module, args]), file=stream)
if module == "scripts.chat_rl":
    flags = dict(a.split("=",1) for a in args if "=" in a)
    out = flags["--output-tag"]
    log = root / "ledger"
    stages = json.loads(log.read_text()) if log.exists() else [
        {"stage":"base_train","flops":10,"uid":"base"}, {"stage":"sft","flops":5,"uid":"sft"}]
    step = len(stages) + 100
    stages.append(dict(stage="rl",uid=out,model_tag=out,step=step,flops=1,
                       parent=":".join(flags[k] for k in ("--source","--model-tag","--model-step")),
                       math_tokens=int(flags["--math-tokens"]),code_tokens=int(flags["--code-tokens"])))
    log.write_text(json.dumps(stages))
    folder = root / "chatrl_checkpoints" / out
    folder.mkdir(parents=True)
    (folder / f"model_{step:06d}.pt").write_bytes(b"fixture")
    ledger = dict(stages=stages, train_flops=sum(s["flops"] for s in stages))
    (folder / f"meta_{step:06d}.json").write_text(json.dumps(dict(compute_ledger=ledger)))
elif module == "scripts.evaluate":
    path = Path(args[args.index("--output")+1])
    path.write_text(json.dumps(dict(summary=dict(num_problems=638,subsets={}),budget=dict(within_budget=True),config={})))
elif module == "scripts.make_submission":
    out = Path(args[args.index("--out")+1])
    (out / "policy").mkdir(parents=True)
    (out / "policy/meta_000105.json").write_text(json.dumps({"compute_ledger":{"stages":json.loads((root/"ledger").read_text())}}))
    (out / "data_card.json").write_text('{"data_flops":0,"sources":[]}')
    (out / "data_manifest.json").write_text(json.dumps(dict(sources=[{}]*9,problems=["changed"] if os.getenv("BAD") else [])))
'''

class RunnerTests(unittest.TestCase):
    def test_prefix_excludes_prefetch_and_preserves_census(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_fixture(Path(tmp))
            options = dict(max_seq_len=9, device_batch_size=2, batch_size=4, buffer_size=2)
            result = census(tmp, FixtureTokenizer(), prefix_steps=2, **options)
            prefix = result.pop("prefix_replay")
            self.assertEqual(result, census(tmp, FixtureTokenizer(), **options))
            self.assertEqual(prefix["consumed_microbatches"], 4)
            self.assertEqual(prefix["target_slots"], 72)
            self.assertEqual(sum(prefix["source_supervised_tokens"].values()), 16)
            self.assertNotIn("optimizer_updates", prefix)
            self.assertEqual(prefix, census(tmp, FixtureTokenizer(), prefix_steps=2, **options)["prefix_replay"])

    def test_equivalent_targets(self):
        common = dict(consumed_microbatches=800, target_slots=50*512*1024, supervised_targets=100,
                      source_supervised_tokens=dict(gsm8k=10, mbpp=1, tinygsm=11, smoltalk=78))
        self.assertEqual(make_targets(dict(common, optimizer_updates=50)),
                         make_targets(dict(common, simulated_steps=50), replay=True))

    def run_fixture(self, tmp, nproc, **extra):
        path = Path(tmp)
        bin_dir = path / ".venv/bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        (bin_dir / "activate").write_text('export PATH="$PWD/.venv/bin:$PATH"\n')
        for tool in ("python", "uv", "torchrun"):
            file = bin_dir / tool
            file.write_text(f"#!{sys.executable}\n" + STUB)
            file.chmod(0o700)
        env = dict(os.environ, PATH=f"{bin_dir}:/usr/bin:/bin", NPROC=str(nproc),
                   NANOCHAT_BASE_DIR=str(path / "fresh run"), **extra)
        return subprocess.run(["bash", str(ROOT / "runs/experiment.sh")], env=env, cwd=tmp,
                              capture_output=True, text=True, timeout=30)

    def test_stage_order_and_dynamic_steps(self):
        for nproc in (1,4):
            with self.subTest(nproc=nproc), tempfile.TemporaryDirectory() as tmp:
                done = self.run_fixture(tmp, nproc)
                self.assertEqual(done.returncode, 0, done.stderr)
                root = Path(tmp) / "fresh run"
                calls = [json.loads(line) for line in (root / "calls").read_text().splitlines()]
                self.assertEqual([c[1].split(".")[-1] for c in calls],
                    ["check_flops","prepare_data","prepare_data","tok_train","sft_token_census",
                     "exp83_feasibility","base_train","chat_sft"] + ["chat_rl"]*4 +
                    ["evaluate","make_submission","evaluate"])
                self.assertEqual([c[0] for c in calls[6:8]], ["python","python"])
                self.assertIn("--require-optimizer-state=1", calls[7][2])
                self.assertEqual([c[0] for c in calls[8:12]], ["torchrun" if nproc>1 else "python"]*4)
                stages = json.loads((root / "ledger").read_text())[2:]
                self.assertEqual([s["parent"].split(":")[-1] for s in stages], ["50","102","103","104"])
                self.assertEqual([(s["math_tokens"],s["code_tokens"]) for s in stages],
                                 [(30000000,0),(0,2500000),(2500000,0),(1000000,0)])
                self.assertIn("rl:d12_exp94_exp86_math_rl_1m:105", calls[-2][2])
                self.assertNotEqual(self.run_fixture(tmp,nproc).returncode, 0)

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertNotEqual(self.run_fixture(tmp,3).returncode, 0)
            failed = self.run_fixture(tmp,1,BAD="1")
            self.assertNotEqual(failed.returncode, 0)
            self.assertIn("Check packaged data", failed.stderr)
