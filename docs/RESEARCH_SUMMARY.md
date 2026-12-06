# CS433 Project 2 research summary

Current evidence: committed full-validation JSON on `main`, `origin/exp04-swiglu`, and `origin/exp12-moe`, plus user-provided Kuma logs and `sacct` excerpts, as catalogued in [the experiment log](EXPERIMENT_LOG.md). Scores are percentages on the official 638-problem `data/val` suite unless labelled diagnostic. These are **observations from individual runs**, not estimates of hidden-test performance or statistically established effects. Exp20 and Exp23A/B/C completed; Exp21/22 were still running in the latest supplied 2026-12-05 snapshot. The project budget is 3e18 cumulative training FLOPs.

## Findings by research question

### Baseline reproduction

Our committed dense d12 FineWeb-only baseline reached **6.01** at 1.057e18 FLOPs (35.23% of budget), versus the starter README's illustrative 8.87 from a different run. This confirms a functioning end-to-end reproduction but also shows run-to-run variability; it does not establish a new baseline expectation. The model used the fixed tokenizer, original SFT mixture and official greedy evaluation.

### Model size and architecture; depth versus width

At about 2.08e18 FLOPs on FineWeb, d12/768 Exp01 scored **7.54**, d24/512 Exp02 **6.32**, and d8/1024 Exp03 **6.07**. The latter two change depth and width together, with adjusted token counts to roughly match compute. A later fixed-width specialized sweep gave d12 Exp05 **15.30**, d14 Exp07 **12.37**, and d16 Exp08 **11.85**, all around 69.3% of budget; the higher-depth models also saw fewer pretraining tokens. These runs favor the tested d12 recipe, but they do not isolate depth from token exposure or stochastic variation. D10 Exp11 scored **9.08** against d12 Exp09 **10.68** at the same 2,520 steps, but 30.50% versus 35.23% of budget, so that pair is not compute matched.

### SwiGLU

On `origin/exp04-swiglu`, the parameter-matched d12 SwiGLU Exp04 reached **7.11** at 69.31% of budget, compared with dense squared-ReLU Exp01's **7.54** at the same recorded compute and FineWeb recipe. One validation run gives no clear improvement. Exp10, the intended SwiGLU plus specialized-data follow-up, was deliberately postponed and never launched. Exp04's architecture and result remain on that branch; no result file is present on `main`.

### Mixture of Experts

On `origin/exp12-moe`, alternating MLP blocks use sparse expert routing with squared-ReLU experts and a load-balancing loss. At about 35.24% of budget with Exp09's 40/30/30 data and original SFT, Exp12 (four experts, top-1) scored **11.52**, Exp13 (eight experts, top-1) **11.16**, and Exp14 (four half-width experts, top-2) **8.03**; dense Exp09 scored **10.68** at 35.23%. Exp12's 0.84-point advantage is small relative to validation noise. Supplied logs show pretraining took **276.08/284.19/276.72 minutes** for Exp12/13/14 versus **141.94 minutes** for dense Exp09, with respective peak allocated GPU memory **18,495/20,037/18,176 MiB** versus **15,894 MiB**. Thus the tested sparse implementations cost substantially more wall time and memory at similar analytical FLOPs. Exp13 adds total parameters and routing overhead without a clear score gain. Exp14 changes routing and expert width together, so its decline cannot be attributed to top-2 routing alone. Router utilization and detailed throughput traces remain unavailable; peak memory alone cannot diagnose expert collapse.

### Pretraining duration

FineWeb-only d12 Exp01 (5,040 steps) scored **7.54**, versus the 2,520-step baseline's **6.01**; compute rose from 35.23% to 69.31%. With 40/30/30 specialized data, d12 Exp05 (5,040 steps) scored **15.30**, versus Exp09 (2,520 steps) **10.68** at the same respective budgets. These results support studying longer training, but the score increase costs about twice the pretraining FLOPs. Exp21 and Exp22 test longer 0/50/50 and 20/40/40 mixtures; results are pending.

### Pretraining data specialization

At 5,040 steps and 69.31% of budget, switching Exp01's FineWeb-only mixture to FineWeb/FineMath/CodeParrot **40/30/30** (Exp05) raised observed score **7.54 → 15.30**, with Python-math accuracy **21% → 43%** and MBPP-easy **0% → 5.5%**. At 2,520 steps and 35.23%, dense d12 Exp09 40/30/30 scored **10.68**; Exp15 20/40/40 **11.70**; Exp16 20/60/20 **9.97**; Exp17 0/50/50 **11.95**; and Exp20 0/30/70 **12.47**. These five short runs have identical recorded FLOPs and unchanged SFT/evaluation, making them the cleanest mixture comparison. **Exp20 is the best completed short-pretraining model**, although its 0.52-point edge over Exp17 is small. More FineMath weight was not monotonically better. Exp21's longer 0/50/50 and Exp22's longer 20/40/40 runs were still running; outcomes are pending.

### SFT mixtures and duration

All Exp18A–E runs start independently from Exp05 base step 5040. Exp05 is the best completed **SFT-only** model at **15.30**. Exp18A's second full original-mixture pass scored **14.49** at 70.46% versus Exp05's 69.31%, so extra SFT did not help in this run. Exp18B's `gsm8k:8,mbpp:8,tinygsm:4,smoltalk:1` scored **11.87**; Exp18D's `4:8:8:1` **11.74**; Exp18E's `1:8:16:0` **9.16**, all at 69.31%. Exp18C omitted SmolTalk and scored **9.88**, but its one-pass data exhausted after about 21 steps and its budget was only 68.45%; it is not compute matched. Python-heavy supervision did not transfer cleanly to the official numeric-answer arithmetic/GSM8K tasks, even when Python-math code accuracy remained higher. Exp28's original-mixture inventory later revealed that SmolTalk accounts for **75.49% of packed conversation tokens** despite `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` weighting. This is a token-allocation observation, not a count of supervised loss tokens; its role in the earlier SFT results remains a hypothesis. A token-balanced SFT comparison is a possible follow-up.

### Intermediate SFT checkpoints

Exp18F evaluated Exp05's existing SFT steps 25, 50 and 75 with the official greedy solver: **4.94**, **14.74**, **14.30**, respectively; final step 85 scored **15.30**. Step 50 already approached the final score at 68.84% versus 69.31% cumulative compute. The non-monotonic checkpoint scores motivate selection on the validation suite, not an assumption that later is always better. These checkpoints share one training lineage and are not independent models.

### Reinforcement learning

The professor's fixed RL pipeline trains from SFT with group-mean advantages, fixed rewards/optimizer/rollouts, and records both generation and policy-gradient FLOPs. Exp23A (20M math tokens), B (20M code), and C (10M/10M) independently started from `sft:d12_exp05_specialized:85`. Their confirmed official scores are **23.28**, **17.71**, and **21.87** at **70.02%** cumulative budget each, versus Exp05's **15.30** at 69.31%. Actual RL ledger increments are **2.139e16**, **2.120e16**, and **2.126e16 FLOPs**, respectively. Exp23A completed 475 optimization steps over 20M tokens in **1,650s** (plus a 55s evaluation); its math accuracy rose sharply, and it is the **best completed model overall**. Exp23B's Python-math accuracy was 51.5% versus Exp23A's 51.0%, but its math-family score was much lower. Exp23C landed between A and B overall. These are single runs, so the relative advantage of math RL needs replication. The fixed logs show mean reward and cumulative tokens but not zero-advantage group counts; actual reward curves and peak RL GPU memory have not been supplied.

**Exp29–33 are prepared; their first submissions failed before training:** Jobs 5215861–5215865 stopped at a malformed required-file loop (`Missing required file: +`), before RL updates or evaluation, so they provide no scores or additional training FLOPs. Corrected runners passed isolated startup fixture tests; Kuma reruns are pending. The proposed experiments are independent math-only RL runs from original final SFT checkpoints. Exp20 (`sft:d12_exp20_code_heavy:85`) receives 20M/50M/100M tokens (Exp29/32/30); Exp05 (`sft:d12_exp05_specialized:85`) receives 50M/100M (Exp33/31), extending Exp23A's 20M point. Both SFT parents have ledger-confirmed 85-step cost. The planner projects cumulative **35.93%/36.97%/38.71%** of the 3e18 budget for Exp20's 20M/50M/100M, and **71.05%/72.79%** for Exp05's 50M/100M. Exp23A's measured rate gives approximately **27.5/68.8/137.5 minutes** of RL training for 20M/50M/100M, before overhead and evaluation. All are below budget; actual rollout and update FLOPs come from each new checkpoint ledger. Exp20 and Exp05 differ in **both pretraining duration and data mixture**, making their comparison a practical compute-allocation study rather than a strict pretraining-duration ablation. The fixed GSM8K RL pool will be revisited on longer runs, so reward saturation or overfitting is possible. Runner tags, wall times and numeric estimates are in the [experiment log](EXPERIMENT_LOG.md).

### Inference diagnostics and official restrictions

Exp19A–D have implemented diagnostic runners for 4/8/16 samples at temperature 0.7 and 8 samples at 0.3, using majority math answers and visible-test code selection. They were **deliberately not launched** because these non-greedy configurations cannot improve the official greedy submission score; no diagnostic score exists. They would reuse Exp05's trained weights and incur no new training FLOPs. **Official grading is one greedy sample** with the fixed solver and a 16,384-token allowance per problem; the official scoring, tool execution and validation/test separation must remain unchanged.

### Curriculum learning

**Exp24–28 completed.** Exp20, the best completed short-pretraining model (12.47 at 35.23%), is their contextual reference. Exp24 and Exp25 independently train dense d12 from scratch for 2,520 steps, comparing 50/50 → 30/70 → 10/90 and its reverse across 630/1,260/630 steps (FineMath/CodeParrot). Both target aggregate **30/70** and ~35.23% cumulative budget. `base_train --mixture-schedule` keeps one continuous optimizer and learning-rate/weight-decay schedule while switching source quotas inside the existing loader; it logs actual packed input tokens by source/stage. This tests *domain order*, not measured difficulty. The loader retains source streams through transitions, but checkpoint resumption does not serialize its document buffer exactly.

**Exp25 reverse domain order** scored **11.7837 at 35.2301%**, below fixed-mixture Exp20's **12.47** at the same recorded FLOPs. FineMath packed-token shares by stage were **10.376%, 30.834%, 53.137%**; aggregate FineMath/CodeParrot consumption was **413,474,196/907,731,564 tokens**, or **31.2952%/68.7048%** against the intended 30/70. The **1.2952-point** aggregate mixture deviation is within tolerance and confirms a changed source order, but limits strict attribution to ordering. Arithmetic and MBPP-easy accuracy rose relative to Exp20, while GSM8K easy, Python math and overall score fell. The opposite-order Exp24 run scored **11.9696 at 35.2301%**, also below Exp20.

**Exp24 progressive code order** scored **11.9696 at 35.2301%** (result commit `aecc3e9`). Its FineMath packed-token shares by stage were **51.375%, 30.692%, 10.227%**; aggregate FineMath/CodeParrot consumption was **406,225,381/914,980,379 tokens**, or **30.7466%/69.2534%**. Exp25's result is in commit `9c8d6d6`. Both schedules satisfied the two-point aggregate tolerance and underperformed Exp20 at identical recorded FLOPs. Their realized aggregate FineMath shares differ by **0.5486 percentage points**, and each has only one run; these limits prevent attributing the differences strictly to ordering.

Exp26 (easy→hard), Exp27 (hard→easy) and Exp28 (seeded random) each start at **`base:d12_exp20_code_heavy:2520`**, use the original SFT mixture and a cap of 85 steps, and are designed to differ only in minibatch order. All initial jobs failed during inventory construction because an early one-pass exhaustion flag was incorrectly treated as an error against 85 steps. The corrected path does not wrap the source, uses only complete optimizer minibatches, derives the learning-rate horizon from the inventory, and charges actual-step FLOPs. All three corrected jobs completed; their committed JSONs report **8.2633, 9.1107 and 12.2051**, respectively, at identical **1.0564980701638164e18 cumulative FLOPs (35.2166%)**. Exp28 is the matched random-order control: hard-to-easy beat easy-to-hard but neither beat random order. Exp20 scored 12.47, but its packing and stopping mechanism differ, so it is contextual rather than strictly matched.

Exp28 job 5215659 reports **1,349 available device microbatches, 84 usable steps, 5 discarded microbatches and 15 partial device rows**; it retains **98,504/98,968 mixture entries (99.53%)** with 74,304 unique source examples. Preliminary Exp26/27 excerpts report the same step count and inventory/multiplicity hashes; final full-log inventory-hash and difficulty-distribution verification remains pending. Exact hashes and per-task accuracies are in the [experiment log](EXPERIMENT_LOG.md). Exp26 had the highest MBPP-easy accuracy of the trio (**8.8%**); Exp27 had the highest GSM8K-easy accuracy (**12.2%**). Task interference, recency effects and imperfect difficulty proxies are possible explanations for the score pattern, not established causes.

Difficulty uses training-answer reasoning/operation counts for GSM8K and Python AST operations/control flow for TinyGSM/MBPP, percentile-normalized within each source. SmolTalk receives a neutral 0.5; dominant task families are interleaved to limit domain-order effects. Exp28's four mean difficulties (**0.5311, 0.5074, 0.5083, 0.5279**) are consistent with an approximately stationary random-order control. The four equal segments average **75.49% SmolTalk, 11.54% GSM8K, 11.68% TinyGSM and 1.30% MBPP** of packed example tokens; SmolTalk ranges from 72.32% to 78.63% by segment. These shares include prompts and exclude padding, so they are not loss-bearing target-token shares. Mixture weights and example counts cannot be read as token allocation. Structural difficulty scores are only proxies, and packing can mix examples of differing difficulty. No validation/test example is used for ranking, and protected data, model, solver and evaluation components remain unchanged.

**Exp34A–C are proposals, not implemented.** Start from Exp20 base step 2520 and target supervised-token shares across GSM8K/MBPP/TinyGSM/SmolTalk of **30/10/30/30** (more balanced), **40/10/30/20** (math/code focus), and **30/5/25/40** (moderate specialization). `--mixture` currently sets example repetitions; it cannot directly guarantee these loss-token shares. A permitted optional SFT sampler would first measure training-only rendered loss masks, then allocate deterministic examples against per-source *actual supervised-token* quotas after packing; it must separately report prompt, loss-bearing and padding tokens. Preserve dense d12, optimizer and 85 steps for Exp20's ~**35.23%** cumulative compute if the inventory permits. MBPP's 446 training examples make high token shares vulnerable to heavy repetition. A matched same-sampler original-allocation control would be needed to isolate token allocation from changed packing. Do not use validation/test data to set quotas. No Exp34 runners or results exist; detailed feasibility and limitations are in the [experiment log](EXPERIMENT_LOG.md).

## Ranking of completed independently trained models

Full official validation scores, descending. Exp18F checkpoints are excluded because they are intermediate states of Exp05, not independent training runs. The budget column is cumulative training FLOPs, not inference FLOPs. Small score gaps should not be overinterpreted.

| Rank | Model | Score | Budget % | Evidence |
| ---: | --- | ---: | ---: | --- |
| 1 | Exp23A math RL from Exp05 | **23.28** | 70.02 | `main` |
| 2 | Exp23C mixed math/code RL from Exp05 | 21.87 | 70.02 | `main` |
| 3 | Exp23B code RL from Exp05 | 17.71 | 70.02 | `main` |
| 4 | Exp05 dense d12, 40/30/30, 5,040 steps | 15.30 | 69.31 | `main` |
| 5 | Exp18A second original SFT pass | 14.49 | 70.46 | `main` |
| 6 | Exp20 dense d12, 0/30/70, 2,520 steps | 12.47 | 35.23 | `main` |
| 7 | Exp07 dense d14, 40/30/30 | 12.37 | 69.28 | `main` |
| 8 | Exp28 random-order SFT control | 12.2051 | 35.2166 | `main` |
| 9 | Exp24 progressive domain curriculum | 11.9696 | 35.2301 | `main` |
| 10 | Exp17 dense d12, 0/50/50, 2,520 steps | 11.95 | 35.23 | `main` |
| 11 | Exp18B math-weighted SFT | 11.87 | 69.31 | `main` |
| 12 | Exp08 dense d16, 40/30/30 | 11.85 | 69.35 | `main` |
| 13 | Exp25 reverse domain curriculum | 11.7837 | 35.2301 | `main` |
| 14 | Exp18D Python-math SFT | 11.74 | 69.31 | `main` |
| 15 | Exp15 dense d12, 20/40/40 | 11.70 | 35.23 | `main` |
| 16 | Exp12 four-expert top-1 MoE | 11.52 | 35.24 | `origin/exp12-moe` |
| 17 | Exp13 eight-expert top-1 MoE | 11.16 | 35.24 | `origin/exp12-moe` |
| 18 | Exp06 dense d14, FineWeb only | 11.15 | 69.28 | `main` |
| 19 | Exp09 dense d12, 40/30/30 short | 10.68 | 35.23 | `main` |
| 20 | Exp16 dense d12, 20/60/20 | 9.97 | 35.23 | `main` |
| 21 | Exp18C no SmolTalk SFT | 9.88 | 68.45 | `main` |
| 22 | Exp18E Python-heavy SFT | 9.16 | 69.31 | `main` |
| 23 | Exp27 hard-to-easy SFT | 9.1107 | 35.2166 | `main` |
| 24 | Exp11 dense d10, 40/30/30 short | 9.08 | 30.50 | `main` |
| 25 | Exp26 easy-to-hard SFT | 8.2633 | 35.2166 | `main` |
| 26 | Exp14 four-expert top-2 MoE | 8.03 | 35.24 | `origin/exp12-moe` |
| 27 | Exp01 dense d12, FineWeb long | 7.54 | 69.31 | `main` |
| 28 | Exp04 SwiGLU d12, FineWeb long | 7.11 | 69.31 | `origin/exp04-swiglu` |
| 29 | Exp02 dense d24/512, FineWeb | 6.32 | 69.32 | `main` |
| 30 | Exp03 dense d8/1024, FineWeb | 6.07 | 69.30 | `main` |
| 31 | Dense d12 baseline, FineWeb short | 6.01 | 35.23 | `main` |

The **best confirmed official configuration** is now `rl:d12_exp23a_math_rl`: Exp05's dense d12/768, 40/30/30 specialized pretraining for 5,040 steps and original SFT, followed by 20M math RL tokens, then greedy evaluation. It scored **23.28** at **2.100710e18 FLOPs (70.02%)**. Exp21/22 could change the ranking when their results become available.

## Next research direction: where to spend training compute

The Exp23 results make **greater pretraining compute versus greater RL compute at matched cumulative budgets** the next controlled question. Exp23A adds 2.139e16 RL FLOPs to Exp05 and gains 7.98 validation points, but Exp05 alone used less total compute, so that pair does not isolate allocation. Exp21/22 train longer but also change the pretraining mixture relative to Exp05; they will inform the comparison, not fully control it. A direct follow-up should keep the dense architecture, tokenizer, pretraining mixture, SFT recipe, evaluation and total ledger FLOPs fixed, then allocate the same additional FLOPs either to continued pretraining or to the fixed RL stage. The relative outcome is a **hypothesis**, not yet an observed finding.

## Compute, uncertainty and reproducibility

- **Matched-compute comparisons:** Exp01 vs Exp04 vs Exp05 (~69.31%); Exp06 vs Exp07 (~69.28%); Exp09 vs Exp12–17 and Exp20/24/25 (~35.23–35.24%); Exp05 vs Exp18B/D/E (69.31%); Exp23A/B/C (~70.02%); Exp26/27/28 (**35.2166%** with the same fixed-inventory SFT recipe). Exp20 is contextual for Exp26–28 because its SFT packing and stopping behavior differ. Exp18A, Exp18C, Exp11, and short-versus-long comparisons are not exactly matched. Branch architectures are evaluated under the same official suite, but no independent-seed repeats or confidence intervals were committed. The README notes subset standard error can reach about 3.5 percentage points.
- **Prefill FLOP correction:** Commit `5fa3db6` changed only `nanochat/gpt.py::estimate_prefill_flops` for full-context attention. The old causal-triangle estimate was **7.31% low** against the official math-SDPA FLOP counter at d12/1024; the corrected dense-square count passes the unchanged 5% check. Prior pretraining and SFT ledger budgets use `estimate_flops()`, which did not change, so their reported training budgets remain valid. Previously saved informational inference-FLOP values remain historical; future RL rollout ledgers use the corrected prefill estimate. `nanochat/compute.py` and the official checker were not changed.
- **Storage:** The team reports that `$HOME` is shared between Jed and Kuma **for the same user**, not automatically across teammates. Its repository and `.venv` are at `$HOME/projects/CS433-project2-LLM`; the baseline also has a personal home backup at `~/nanochat_backup/baseline`. The Jed and Kuma `/scratch/$USER/nanochat` directories are **cluster-specific**: Jed's CPU job prepares RL data; a manual `rsync` copies `data/rl/` and manifests to Kuma; Kuma L40S jobs read prepared data/tokenizer and write checkpoints on its scratch. The team directory is `/work/cs-433/RN`, but its quota prevented archiving large checkpoints there. Runners, configs and small result JSONs are versioned in Git. SCITAS describes `/scratch` as temporary high-performance storage with a deletion policy; important checkpoints need a separately verified durable copy. See [SCITAS filesystem guidance](https://scitas-doc.epfl.ch/user-guide/data-management/how-to-use-filesystems/) and [scratch policy](https://scitas-doc.epfl.ch/storage/scratch_fs/).
- **Reproduce:** Select the commit/branch named in the experiment log; use the fixed tokenizer and only catalog data built by `scripts.prepare_data`, with the runner's mixture JSON. Run its isolated pretraining → SFT → `scripts.evaluate` chain (or the Exp18/19/23 checkpoint source specified in its runner). The MoE and SwiGLU code/results live on their respective branches; do not assume those architectures exist on `main`. Preserve manifest fingerprints and checkpoint ledgers, run `scripts.check_flops` on the architecture, and evaluate the final submission with official greedy defaults. The full reproduction runners on the MoE branch also describe dataset/tokenizer preparation; the SCITAS runners reuse prepared scratch data.
- **Operational evidence:** The supplied Kuma logs give pretraining/SFT training times, their peak allocated GPU memory, and Slurm elapsed for completed jobs; the experiment log records them. Exp23A's separate RL training time is known, but Exp23A/B/C peak GPU memory, B/C separate RL training times, RL reward curves and zero-advantage counts are unavailable in the supplied evidence. Exp21/22 scores and final operational metrics remain pending; Exp19 was not run. Scores are validation-only, on small subsets, with no hidden-test or independent-seed replication.

## Remaining research questions

Will Exp21's 5,040-step 0/50/50 or Exp22's 20/40/40 beat Exp20 or Exp23A? At the **same cumulative FLOPs**, is continued pretraining or fixed RL the better next investment? Do math-RL gains scale from 20M to 50M/100M tokens on Exp20 and Exp05, and how much does starting-model quality matter? Is Exp23A's gain reproducible, and how do reward sparsity and math/code tradeoffs vary with RL tokens? Do MoE routing gains survive repeated seeds and measured memory/throughput costs? Can either domain schedule beat Exp20 across independent seeds with aggregate source shares matched more closely? Would controlling loss-bearing SFT tokens improve on example-weighted mixtures? These remain open until further controlled runs and operational logs are recorded.
