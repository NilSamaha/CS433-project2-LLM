# Diagnostic assurance and Exp81 feasibility

Status: static inspection and synthetic validation, 8 December 2026. The local checkout has official result JSONs but no Kuma weights, metadata, tokenizer or prepared training data. No real checkpoint diagnostic has run.

## Checkpoint and dataset checks

The paired raw-output pilot targets Exp69 math/code RL steps **757/105**, Exp77 **715/67**, and Exp78 **784/109**. A user-supplied Kuma listing established the model-file steps, not metadata contents. The reward panel additionally targets Exp68/73/69/74/75 SFT steps **25/40/50/60/70**, Exp48 SFT step **85**, and the three math-RL checkpoints. Both runners require exact model/metadata pairs, expected parent tags, matching official 638-problem result ledgers and the fixed tokenizer SHA256 from the Exp34 census before inference. The raw-output runner's 32-problem pilot uses eight deterministic IDs per validation subset; the reward runner uses 32 math and 32 code *training* problems (16 TinyGSM, 16 MBPP). Every checkpoint in a run receives the same IDs and seeds. Expanded reward mode uses 128 per domain; raw-output full mode evaluates all 638.

`scripts.research_assurance` checks exact checkpoint identity, ledger sums, distinct stage UIDs and source fingerprints against prepared manifests. Its optional `--verify-content` hashes actual prepared outputs; the default checks the manifest's fingerprint structure but **does not verify data bytes**. Manifest `counts`, `decontamination.removed`, `excluded`, suite signatures and input hashes are recorded for review. A matching manifest supports provenance and the standard 13/8-gram decontamination process; it does not prove zero residual overlap, nor can this local machine check the hidden evaluation pool. The RL reward panel uses only `data/rl/{gsm8k,tinygsm,mbpp}/train.jsonl`; its manifest specification and exclusion signature are checked against the fixed RL implementation. No validation or test row is used for reward analysis.

Example read-only Kuma command after pulling the diagnostic commit (the output path must be new):

```bash
cd "$HOME/projects/CS433-project2-LLM"
source .venv/bin/activate
export NANOCHAT_BASE_DIR="/scratch/$USER/nanochat"
python -m scripts.research_assurance --base-dir "$NANOCHAT_BASE_DIR" \
  --model rl:d12_exp69_sft50_math_rl_30m:757 \
  --model rl:d12_exp69_sft50_code_rl_5m:105 \
  --model rl:d12_exp77_exp61_sft50_math_rl_30m:715 \
  --model rl:d12_exp77_exp61_sft50_code_rl_5m:67 \
  --model rl:d10_exp78_exp66_sft50_math_rl_30m:784 \
  --model rl:d10_exp78_exp66_sft50_code_rl_5m:109 \
  --verify-content --output "$NANOCHAT_BASE_DIR/diagnostics/assurance/checkpoints.json"
```

Inspect all returned manifest removal counts, suite signatures and input hashes against the prepared-data provenance before claiming data integrity. Record any absent source files or changed fingerprints as failures. The command reads large pretraining shards when `--verify-content` is set, so run it on an appropriate CPU allocation; omit that flag for a quick metadata-only pass.

## Compute and reproducibility

The official **lineage** budget is the cumulative `compute_ledger.train_flops` of a selected checkpoint, at most 3e18 FLOPs. The assurance inventory sums shared stage UIDs once and collapses intermediate saves of the same output tag/parent to their largest saved stage. This assumes tags were not reused for independent training runs. That sum is only a lower bound on **exploration** compute: training that failed after updates but before a save, abandoned stages, and independently repeated jobs require Slurm logs and accounting. Failed startup jobs that performed no updates contribute zero training FLOPs but nonzero allocated GPU time. Reconcile job IDs with `sacct -j <id-list> --format=JobID,JobName,State,ExitCode,Elapsed,AllocTRES` and the `Training FLOPs of this run` log lines. Keep allocated GPU hours distinct from model FLOPs. Report raw-output and reward-panel inference FLOPs separately; rule-based selection costs no declared neural `C_data`, while any neural data-selection cost belongs in the data card, outside the 3e18 lineage budget.

The protected files in README §7 remain unchanged by these diagnostics. The official `scripts.check_flops` procedure and its 5% tolerance are untouched; local dense CPU verification passed on 8 December. Before a final submission, use the selected checkpoint's exact tokenizer, data manifests, runner, code revision and complete inherited ledger; run `scripts.make_submission` and the official `scripts.evaluate --submission` dry run on a machine with the weights. The local checkout cannot perform that packaging test. A clean reconstruction also needs prepared FineMath/CodeParrot and SFT/RL training data, fixed tokenizer, Exp48/61/66 base configurations, optimizer state for base-to-SFT continuation, library environment (`pyproject.toml` and `uv.lock`), GPU hardware and each independent stage schedule. Exp48 pretraining alone measured 280.28 minutes on L40S; reconstructing an entire candidate lineage requires many additional GPU hours and should be estimated per chosen lineage from its original Slurm logs.

The team work directory `/work/cs-433/RN` has a quota that prevented large checkpoint archival. A personal-home baseline backup exists at `~/nanochat_backup/baseline`; home is shared between Jed and Kuma only for the same user, not teammates. No durable independent backup of the Exp69/77/78 candidate weights is confirmed. Identify sufficient storage and create a verified backup before any destructive cleanup; this diagnostic never moves or overwrites weights.

## Exp81 feasibility (no runner)

The intended control compares Exp69's independent **50-step** SFT schedule with the first 50 updates of an **explicit 85-step** schedule, both starting from `base:d12_exp48_code_heavy_long_base:5040` and each followed by an independent 30M math-RL run. The existing scripts permit `--num-iterations=85 --save-every=50`; the SFT loop saves at step 50 after 50 optimizer updates, before update 51. `--num-iterations` enters the SFT progress and learning-rate calculation and the stopping condition. It does not directly enter source selection or best-fit packing. Thus a matched 50-step data prefix is plausible with the same seed, mixture `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`, device batch 32, global batch 512, context 1024, and loaded base optimizer state. **It must be verified**, including packed token IDs and loss masks, not inferred from matching example counts.

The original Exp48 85-step SFT runner saved every 25 steps, so a step-50 checkpoint may already exist. However, that run used the default one-pass, **dataset-progress** learning-rate schedule; it is not an equivalent explicit-85-step control. Its step-50 metadata/optimizer availability must also be checked on Kuma. An explicit-85 run should confirm identical base weights, full Muon/AdamW optimizer state, initial LR and momentum, random seeds, packed rows and masks, update count, and whether saving changes RNG or data-loader state. If those checks fail, the comparison has residual data/optimizer confounds. The later RL runs start new optimizer, LR schedule and problem stream independently; use the same 30M target and verify token overshoot and inherited ledgers. A 50-step selected lineage is projected near **2.10e18** cumulative FLOPs, with the full 85-step control consuming additional exploration compute. No Exp81 experiment or training job has been implemented or launched.
