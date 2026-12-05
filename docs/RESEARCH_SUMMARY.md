# CS433 Project 2 research summary

Current evidence: committed full-validation JSON on `main`, `origin/exp04-swiglu`, and `origin/exp12-moe`, as catalogued in [the experiment log](EXPERIMENT_LOG.md). Scores are percentages on the official 638-problem `data/val` suite unless labelled diagnostic. These are **observations from individual runs**, not estimates of hidden-test performance or statistically established effects. Exp20–23 were running in a user-provided Kuma queue snapshot on 2026-12-05; their outcomes remain pending. The project budget is 3e18 cumulative training FLOPs.

## Findings by research question

### Baseline reproduction

Our committed dense d12 FineWeb-only baseline reached **6.01** at 1.057e18 FLOPs (35.23% of budget), versus the starter README's illustrative 8.87 from a different run. This confirms a functioning end-to-end reproduction but also shows run-to-run variability; it does not establish a new baseline expectation. The model used the fixed tokenizer, original SFT mixture and official greedy evaluation.

### Model size and architecture; depth versus width

At about 2.08e18 FLOPs on FineWeb, d12/768 Exp01 scored **7.54**, d24/512 Exp02 **6.32**, and d8/1024 Exp03 **6.07**. The latter two change depth and width together, with adjusted token counts to roughly match compute. A later fixed-width specialized sweep gave d12 Exp05 **15.30**, d14 Exp07 **12.37**, and d16 Exp08 **11.85**, all around 69.3% of budget; the higher-depth models also saw fewer pretraining tokens. These runs favor the tested d12 recipe, but they do not isolate depth from token exposure or stochastic variation. D10 Exp11 scored **9.08** against d12 Exp09 **10.68** at the same 2,520 steps, but 30.50% versus 35.23% of budget, so that pair is not compute matched.

### SwiGLU

On `origin/exp04-swiglu`, the parameter-matched d12 SwiGLU Exp04 reached **7.11** at 69.31% of budget, compared with dense squared-ReLU Exp01's **7.54** at the same recorded compute and FineWeb recipe. One validation run gives no clear improvement. Its architecture and result remain on that branch; no result file is present on `main`.

### Mixture of Experts

On `origin/exp12-moe`, alternating MLP blocks use sparse expert routing with squared-ReLU experts and a load-balancing loss. At about 35.24% of budget with Exp09's 40/30/30 data and original SFT, Exp12 (four experts, top-1) scored **11.52**, Exp13 (eight experts, top-1) **11.16**, and Exp14 (four half-width experts, top-2) **8.03**; dense Exp09 scored **10.68** at 35.23%. Exp12's 0.84-point advantage is small relative to validation noise. Exp13 adds total parameters and routing overhead without a clear score gain. Exp14 changes routing and expert width together, so its decline cannot be attributed to top-2 routing alone. Router utilization, peak GPU memory and throughput logs are not committed; these are necessary to assess expert collapse and efficiency, especially for eight experts.

### Pretraining duration

FineWeb-only d12 Exp01 (5,040 steps) scored **7.54**, versus the 2,520-step baseline's **6.01**; compute rose from 35.23% to 69.31%. With 40/30/30 specialized data, d12 Exp05 (5,040 steps) scored **15.30**, versus Exp09 (2,520 steps) **10.68** at the same respective budgets. These results support studying longer training, but the score increase costs about twice the pretraining FLOPs. Exp21 and Exp22 test longer 0/50/50 and 20/40/40 mixtures; results are pending.

### Pretraining data specialization

At 5,040 steps and 69.31% of budget, switching Exp01's FineWeb-only mixture to FineWeb/FineMath/CodeParrot **40/30/30** (Exp05) raised observed score **7.54 → 15.30**, with Python-math accuracy **21% → 43%** and MBPP-easy **0% → 5.5%**. At 2,520 steps and 35.23%, dense d12 Exp09 40/30/30 scored **10.68**; Exp15 20/40/40 **11.70**; Exp16 20/60/20 **9.97**; Exp17 0/50/50 **11.95**. The four short runs have identical recorded FLOPs and unchanged SFT/evaluation, making them the cleanest mixture comparison. More FineMath weight was not monotonically better. Exp20's 0/30/70 code-heavy run, Exp21's longer 0/50/50 run, and Exp22's longer 20/40/40 run are running with no recorded outcomes.

### SFT mixtures and duration

All Exp18A–E runs start independently from Exp05 base step 5040. Original SFT Exp05 remains best at **15.30**. Exp18A's second full original-mixture pass scored **14.49** at 70.46% versus Exp05's 69.31%, so extra SFT did not help in this run. Exp18B's `gsm8k:8,mbpp:8,tinygsm:4,smoltalk:1` scored **11.87**; Exp18D's `4:8:8:1` **11.74**; Exp18E's `1:8:16:0` **9.16**, all at 69.31%. Exp18C omitted SmolTalk and scored **9.88**, but its one-pass data exhausted after about 21 steps and its budget was only 68.45%; it is not compute matched. Python-heavy supervision did not transfer cleanly to the official numeric-answer arithmetic/GSM8K tasks, even when Python-math code accuracy remained higher.

### Intermediate SFT checkpoints

Exp18F evaluated Exp05's existing SFT steps 25, 50 and 75 with the official greedy solver: **4.94**, **14.74**, **14.30**, respectively; final step 85 scored **15.30**. Step 50 already approached the final score at 68.84% versus 69.31% cumulative compute. The non-monotonic checkpoint scores motivate selection on the validation suite, not an assumption that later is always better. These checkpoints share one training lineage and are not independent models.

### Reinforcement learning

The professor's fixed RL pipeline trains from SFT with group-mean advantages, fixed rewards/optimizer/rollouts, and records both generation and policy-gradient FLOPs. Exp23A (20M math tokens), B (20M code), and C (10M/10M) independently start from `sft:d12_exp05_specialized:85`. Each was planned at roughly **2.089e16 additional FLOPs**, reaching about **2.100e18 (70.01%)** cumulative; exact ledgers depend on actual rollouts. All three were running in the queue snapshot, with **no committed reward or validation result**. RL data are prepared by the fixed `scripts.prepare_data --rl` pipeline, separately from SFT data. The fixed logs show mean reward and cumulative tokens but not zero-advantage group counts. No RL benefit is yet established.

### Inference diagnostics and official restrictions

Exp19A–D have diagnostic runners for 4/8/16 samples at temperature 0.7 and 8 samples at 0.3, using majority math answers and visible-test code selection. No result JSON is committed, so their effects are unknown. They reuse Exp05's trained weights and incur no new training FLOPs. **Official grading is one greedy sample** with the fixed solver and a 16,384-token allowance per problem; diagnostic sampling settings cannot be substituted for the official submission evaluation. The official scoring, tool execution and validation/test separation must remain unchanged.

### Planned curriculum learning

**Exp24–28 are reserved identifiers, not completed or configured experiments.** Candidate research questions are whether a staged general-to-specialized data schedule, the reverse order, math/code ordering, or gradual mixture changes improve over the best fixed mixtures at matched total tokens and FLOPs. Designs must fix architecture, tokenizer, SFT, evaluation and data catalog, vary one schedule at a time, and account for every continued-pretraining stage in the ledger. No runner, checkpoint, score or duration is yet claimed for Exp24–28.

## Ranking of completed independently trained models

Full official validation scores, descending. Exp18F checkpoints are excluded because they are intermediate states of Exp05, not independent training runs. The budget column is cumulative training FLOPs, not inference FLOPs. Small score gaps should not be overinterpreted.

| Rank | Model | Score | Budget % | Evidence |
| ---: | --- | ---: | ---: | --- |
| 1 | Exp05 dense d12, 40/30/30, 5,040 steps | **15.30** | 69.31 | `main` |
| 2 | Exp18A second original SFT pass | 14.49 | 70.46 | `main` |
| 3 | Exp07 dense d14, 40/30/30 | 12.37 | 69.28 | `main` |
| 4 | Exp17 dense d12, 0/50/50, 2,520 steps | 11.95 | 35.23 | `main` |
| 5 | Exp18B math-weighted SFT | 11.87 | 69.31 | `main` |
| 6 | Exp08 dense d16, 40/30/30 | 11.85 | 69.35 | `main` |
| 7 | Exp18D Python-math SFT | 11.74 | 69.31 | `main` |
| 8 | Exp15 dense d12, 20/40/40 | 11.70 | 35.23 | `main` |
| 9 | Exp12 four-expert top-1 MoE | 11.52 | 35.24 | `origin/exp12-moe` |
| 10 | Exp13 eight-expert top-1 MoE | 11.16 | 35.24 | `origin/exp12-moe` |
| 11 | Exp06 dense d14, FineWeb only | 11.15 | 69.28 | `main` |
| 12 | Exp09 dense d12, 40/30/30 short | 10.68 | 35.23 | `main` |
| 13 | Exp16 dense d12, 20/60/20 | 9.97 | 35.23 | `main` |
| 14 | Exp18C no SmolTalk SFT | 9.88 | 68.45 | `main` |
| 15 | Exp18E Python-heavy SFT | 9.16 | 69.31 | `main` |
| 16 | Exp11 dense d10, 40/30/30 short | 9.08 | 30.50 | `main` |
| 17 | Exp14 four-expert top-2 MoE | 8.03 | 35.24 | `origin/exp12-moe` |
| 18 | Exp01 dense d12, FineWeb long | 7.54 | 69.31 | `main` |
| 19 | Exp04 SwiGLU d12, FineWeb long | 7.11 | 69.31 | `origin/exp04-swiglu` |
| 20 | Exp02 dense d24/512, FineWeb | 6.32 | 69.32 | `main` |
| 21 | Exp03 dense d8/1024, FineWeb | 6.07 | 69.30 | `main` |
| 22 | Dense d12 baseline, FineWeb short | 6.01 | 35.23 | `main` |

The **best confirmed official configuration** remains `sft:d12_exp05_specialized` (dense d12/768, 40/30/30 specialized pretraining for 5,040 steps, original SFT, greedy evaluation): **15.30**, **2.079e18 FLOPs**, **69.31%** of budget. Exp20–23 could change this ranking once their results are committed.

## Compute, uncertainty and reproducibility

- **Matched-compute comparisons:** Exp01 vs Exp04 vs Exp05 (~69.31%); Exp06 vs Exp07 (~69.28%); Exp09 vs Exp12–17 (~35.23–35.24%); Exp05 vs Exp18B/D/E (69.31%). Exp18A, Exp18C, Exp11, and short-versus-long comparisons are not exactly matched. Branch architectures are evaluated under the same official suite, but no independent-seed repeats or confidence intervals were committed. The README notes subset standard error can reach about 3.5 percentage points.
- **Prefill FLOP correction:** Commit `5fa3db6` changed only `nanochat/gpt.py::estimate_prefill_flops` for full-context attention. The old causal-triangle estimate was **7.31% low** against the official math-SDPA FLOP counter at d12/1024; the corrected dense-square count passes the unchanged 5% check. Prior pretraining and SFT ledger budgets use `estimate_flops()`, which did not change, so their reported training budgets remain valid. Previously saved informational inference-FLOP values remain historical; future RL rollout ledgers use the corrected prefill estimate. `nanochat/compute.py` and the official checker were not changed.
- **Storage:** The team reports a shared `$HOME` between Jed and Kuma with repository and `.venv` at `$HOME/projects/CS433-project2-LLM`. Their `/scratch/$USER/nanochat` directories are **cluster-specific**: Jed's CPU job prepares fixed RL data; a manual `rsync` copies only `data/rl/` and manifests to Kuma; Kuma L40S jobs read prepared data/tokenizer and write checkpoints under scratch. The repo's runners, configs and small result JSONs are versioned in shared home. SCITAS describes `/work` as team-oriented longer-term storage and `/scratch` as temporary high-performance storage with a deletion policy; **the team's actual `/work` path and any checkpoint archive there are not recorded**. See [SCITAS filesystem guidance](https://scitas-doc.epfl.ch/user-guide/data-management/how-to-use-filesystems/) and [scratch policy](https://scitas-doc.epfl.ch/storage/scratch_fs/). Important checkpoints on scratch need a separately verified durable copy.
- **Reproduce:** Select the commit/branch named in the experiment log; use the fixed tokenizer and only catalog data built by `scripts.prepare_data`, with the runner's mixture JSON. Run its isolated pretraining → SFT → `scripts.evaluate` chain (or the Exp18/19/23 checkpoint source specified in its runner). The MoE and SwiGLU code/results live on their respective branches; do not assume those architectures exist on `main`. Preserve manifest fingerprints and checkpoint ledgers, run `scripts.check_flops` on the architecture, and evaluate the final submission with official greedy defaults. The full reproduction runners on the MoE branch also describe dataset/tokenizer preparation; the SCITAS runners reuse prepared scratch data.
- **Missing evidence:** No measured job durations, peak GPU memory, throughput, MoE utilization, Exp19 diagnostic outputs, Exp20–23 outcomes or RL reward traces are committed. Recover these from Kuma/Jed Slurm logs and checkpoint metadata. Exp10's assignment/status and any curriculum designs need team notes. Scores are validation-only, on small subsets, with no hidden-test or independent-seed replication.

## Remaining research questions

Will 5,040-step 0/50/50 or 20/40/40 pretraining close the gap to Exp05? Does code-heavy 0/30/70 help MBPP without damaging math? Can 20M-token fixed RL improve the Exp05 checkpoint, and are rewards sufficiently nonzero for learning? Do MoE routing gains survive repeated seeds and measured memory/throughput costs? Can a controlled curriculum beat the best fixed mixture at matched compute? These are open until the pending experiments and operational logs are recorded.
