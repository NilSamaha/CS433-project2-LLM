# CS433 Project 2 research summary

Current evidence: committed full-validation JSON on `main`, `origin/exp04-swiglu`, and `origin/exp12-moe`, plus user-provided Kuma logs and `sacct` excerpts, as catalogued in [the experiment log](EXPERIMENT_LOG.md). Scores are percentages on the official 638-problem `data/val` suite unless labelled diagnostic. These are **observations from individual runs**, not estimates of hidden-test performance or statistically established effects. Exp20–22, Exp23A/B/C, Exp24–33, Exp35 and Exp37–43 have committed results. Exp34 and Exp36 remain unimplemented; Exp44–48 are prepared but not run. The project budget is 3e18 cumulative training FLOPs.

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

FineWeb-only d12 Exp01 (5,040 steps) scored **7.54**, versus the 2,520-step baseline's **6.01**; compute rose from 35.23% to 69.31%. With 40/30/30 specialized data, d12 Exp05 (5,040 steps) scored **15.30**, versus Exp09 (2,520 steps) **10.68** at the same respective budgets. These results support studying longer training, but the score increase costs about twice the pretraining FLOPs. At 5,040 steps, Exp21 0/50/50 scored **17.6035** and Exp22 20/40/40 scored **14.0351**, both at 69.3107%; Exp21 is the best observed SFT-only starting model. Their short-mixture references (Exp17/15) used half as many pretraining steps, so those pairs are not compute matched.

### Pretraining data specialization

At 5,040 steps and 69.31% of budget, switching Exp01's FineWeb-only mixture to FineWeb/FineMath/CodeParrot **40/30/30** (Exp05) raised observed score **7.54 → 15.30**, with Python-math accuracy **21% → 43%** and MBPP-easy **0% → 5.5%**. At 2,520 steps and 35.23%, dense d12 Exp09 40/30/30 scored **10.68**; Exp15 20/40/40 **11.70**; Exp16 20/60/20 **9.97**; Exp17 0/50/50 **11.95**; and Exp20 0/30/70 **12.47**. These five short runs have identical recorded FLOPs and unchanged SFT/evaluation, making them the cleanest mixture comparison. **Exp20 is the best completed short-pretraining model**, although its 0.52-point edge over Exp17 is small. More FineMath weight was not monotonically better. The committed longer-mixture Exp21/22 results are **17.6035/14.0351** at **69.3107%**; neither comparison with its short counterpart is compute matched.

### SFT mixtures and duration

All Exp18A–E runs start independently from Exp05 base step 5040. Exp21 is the best observed **SFT-only** model at **17.6035**; Exp05 is the reference for this Exp18 SFT ablation at **15.30**. Exp18A's second full original-mixture pass scored **14.49** at 70.46% versus Exp05's 69.31%, so extra SFT did not help in this run. Exp18B's `gsm8k:8,mbpp:8,tinygsm:4,smoltalk:1` scored **11.87**; Exp18D's `4:8:8:1` **11.74**; Exp18E's `1:8:16:0` **9.16**, all at 69.31%. Exp18C omitted SmolTalk and scored **9.88**, but its one-pass data exhausted after about 21 steps and its budget was only 68.45%; it is not compute matched. Python-heavy supervision did not transfer cleanly to the official numeric-answer arithmetic/GSM8K tasks, even when Python-math code accuracy remained higher. Exp28's original-mixture inventory later revealed that SmolTalk accounts for **75.49% of packed conversation tokens** despite `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` weighting. This is a token-allocation observation, not a count of supervised loss tokens; its role in the earlier SFT results remains a hypothesis. A token-balanced SFT comparison is a possible follow-up.

### Intermediate SFT checkpoints

Exp18F evaluated Exp05's existing SFT steps 25, 50 and 75 with the official greedy solver: **4.94**, **14.74**, **14.30**, respectively; final step 85 scored **15.30**. Step 50 already approached the final score at 68.84% versus 69.31% cumulative compute. The non-monotonic checkpoint scores motivate selection on the validation suite, not an assumption that later is always better. These checkpoints share one training lineage and are not independent models.

### Reinforcement learning

The professor's fixed RL pipeline trains from SFT with group-mean advantages, fixed rewards/optimizer/rollouts, and records both generation and policy-gradient FLOPs. Exp23A (20M math tokens), B (20M code), and C (10M/10M) independently started from `sft:d12_exp05_specialized:85`. Their confirmed official scores are **23.28**, **17.71**, and **21.87** at **70.02%** cumulative budget each, versus Exp05's **15.30** at 69.31%. Actual RL ledger increments are **2.139e16**, **2.120e16**, and **2.126e16 FLOPs**, respectively. Exp23A completed 475 optimization steps over 20M tokens in **1,650s** (plus a 55s evaluation); its math accuracy rose sharply, and it was the best completed model before Exp40. Exp23B's Python-math accuracy was 51.5% versus Exp23A's 51.0%, but its math-family score was much lower. Exp23C landed between A and B overall. These are single runs, so the relative advantage of math RL needs replication. The fixed logs show mean reward and cumulative tokens but not zero-advantage group counts; actual reward curves and peak RL GPU memory have not been supplied.

**Math-only RL scaling:** The first Exp29–33 submissions (jobs 5215861–5215865) failed before training at `Missing required file: +`; the corrected runners retained their validation checks. Exp29 (20M from Exp20) subsequently scored **22.8709 at 35.9442%**. The committed 50M results are **Exp32: 17.1760 at 36.9963%** from Exp20 (job 5215902, reported runtime 01:02:43), and **Exp33: 21.5221 at 71.1627%** from Exp05 (job 5215903, reported runtime 01:14:49). Actual additional RL FLOPs were **2.1423e16**, **5.2987e16** and **5.5559e16** for Exp29/32/33, respectively. The committed 100M results are **Exp30: 12.7372 at 38.7705%** from Exp20 (job 5215900, reported 01:59:33) and **Exp31: 15.5876 at 72.9309%** from Exp05 (job 5215901, reported 02:09:28). Their additional RL FLOPs were **1.0620975633659126e17** and **1.0860504025614586e17**, respectively. All completed models were evaluated with the official greedy configuration.

| Starting SFT model | 0 RL | 20M math RL | 30M math RL | 50M math RL | 100M math RL |
| --- | ---: | ---: | ---: | ---: | ---: |
| Exp20 | 12.47 | Exp29 22.87 | Exp40 **24.81** | Exp32 17.18 | Exp30 12.74 |
| Exp05 | 15.30 | Exp23A 23.28 | Exp43 **25.99** | Exp33 21.52 | Exp31 15.59 |

**Observed trade-off:** The 50M runs scored below their independently trained 20M counterparts, despite higher cumulative compute: **22.87→17.18** for Exp20 and **23.28→21.52** for Exp05. Arithmetic rose **35→43%** and **15→33%**, while MBPP easy fell **2.2→0%** and **3.3→0%**, Python math fell **40→15.5%** and **51→32%**, and GSM8K easy fell **14.29→10.20%** and **23.81→21.09%**. Catastrophic forgetting or math over-specialization is a **supported hypothesis**, not a demonstrated mechanism; changed answer formatting or generation behavior could also explain part of the validation drop. The Exp05 lineage declined less (**1.75 versus 5.69 score points**), but Exp05 and Exp20 differ in **both pretraining duration and data mixture**. Each RL horizon starts independently from its original SFT checkpoint and has a different learning-rate schedule, so these are not intermediate checkpoints of a shared trajectory. Single runs and small evaluation subsets do not establish significance.

**100M finding:** Both independently trained lineages show **20M > 50M > 100M** overall validation scores for the tested math-only horizons. At 100M, each achieved **zero correct on both coding subsets** (MBPP easy 0/91, Python math 0/200), while retaining mathematical task performance: Exp30 arithmetic/GSM8K easy **28.5%/22.45%** and Exp31 **36.5%/25.85%**. The result JSONs give mean inference lengths of **398.63** and **220.11** tokens, respectively. The team reports final RL steps **1813/2016**, successful exit codes **0:0**, and evaluation times **56s/39s**. These results are strong evidence **consistent with** catastrophic forgetting or over-specialization of *observed performance*, not proof of erased coding knowledge. Answer formatting and generation changes could also cause validation failures. The horizons are independent runs with different learning-rate schedules; the two parents differ in pretraining duration and mixture. Single runs and validation subsets do not establish statistical significance.

**Research status:** The tested math-only duration search is complete, with 30M best observed in both lineages. Exp35 and Exp37–43 have completed. Exp44–48 are prepared but not run; intermediate checkpoint analysis, generated-answer-format analysis, supervised-token-balanced SFT and repeated seeds remain open. Exp36 (100M math-only RL from Exp21) and 250M/500M math-only RL remain deprioritized. Compare new mixed and sequential RL outcomes with the 30M math-only controls. Different parent mixtures and durations preclude a strict Exp05-versus-Exp20 pretraining-duration ablation. Runner tags and cumulative FLOPs are in the [experiment log](EXPERIMENT_LOG.md).

**Exp35 and Exp37–40 completed.** Every run starts independently from the original SFT checkpoint at step 85, uses the fixed RL pipeline, and retains the parent's ledger. Planned totals combine that ledger with `scripts.plan_budget.stage_cost`; runtime ranges extrapolate observed math and mixed RL jobs and exclude queueing.

| Experiment and hypothesis | Parent; math/code RL tokens | Comparison | Planned budget | Expected runtime |
| --- | --- | --- | ---: | --- |
| Exp35: stronger SFT starting quality may improve the 20M result | Exp21; 20M/0 | Exp23A and Exp29 | 70.0072% | ~30–45m |
| Exp37: mixed rewards may preserve coding | Exp20; 25M/25M | Exp32, 50M math-only | 36.9713% | ~3–5h |
| Exp38: mixed rewards may reduce Exp05-lineage degradation | Exp05; 25M/25M | Exp33, 50M math-only | 71.0519% | ~3–5h |
| Exp39: shorter math RL may retain coding | Exp20; 10M/0 | Exp29, 20M math-only | 35.5784% | ~15–25m |
| Exp40: an intermediate horizon may locate a useful duration | Exp20; 30M/0 | Exp29 (20M), Exp32 (50M) | 36.2748% | ~40–60m |

**Exp37 observed mixed RL:** The committed `results/d12_exp37_exp20_mixed_rl_50m.json` (commit `007780d`) reports **14.8155 at 36.9320%** (**1.1079586393830319e18 cumulative FLOPs**, including **5.105484799411421e16 RL FLOPs**) after 25M math + 25M code tokens from Exp20. Arithmetic/GSM8K easy/Python math/MBPP easy were **30.5/4.76/24.0/0.0%** on the official 638-problem greedy suite. Job 5216125 completed 0:0 in 01:26:11 per the team report. Against token-matched Exp32 (50M math-only), score fell **17.1760→14.8155**; Python math rose **15.5→24.0%**, arithmetic fell **43.0→30.5%**, GSM8K easy fell **10.20→4.76%**, and MBPP easy stayed at **0%**. This 50/50 allocation partly mitigated Python-math degradation but did not recover MBPP or overall performance. The RL ledgers differ (**5.1055e16** versus **5.2987e16 FLOPs**), so the runs are token-matched but not exactly FLOP-matched. Other mixes and shorter or sequential RL remain untested; output formatting and generation changes remain possible explanations.

**Exp38 observed mixed RL:** The committed `results/d12_exp38_exp05_mixed_rl_50m.json` (commit `33efdd3`) reports **21.8507 at 71.1170%** (**2.133509561436015e18 cumulative FLOPs**, including **5.418828279179122e16 RL FLOPs**) after 25M math + 25M code tokens from Exp05. Arithmetic/GSM8K easy/Python math/MBPP easy were **21.5/20.41/40.0/5.49%**. Job 5216126 completed 0:0 in 01:53:34 per the team report. Versus token-matched Exp33 (50M math-only), overall score rose **21.5221→21.8507**, MBPP easy **0→5.49%** and Python math **32→40%**, while arithmetic fell **33→21.5%** and GSM8K easy **21.09→20.41%**. Both Exp37 and Exp38 partly mitigated coding-subset degradation relative to their 50M math-only references, but neither outscored its lineage's 30M math-only run. This one 50/50 allocation does not establish whether other mixed schedules help.

**Exp44–46 are now prepared, not run.** Exp44/45 test asymmetric mixed RL from original Exp20 SFT; Exp46 tests a new short code-RL stage after Exp40. Exp47 extends that sequential question to Exp43, and Exp48 tests longer Exp20-mixture pretraining before original SFT and 30M math RL. See the planned-round section below; no validation result is claimed for Exp44–48.

The committed follow-up JSONs report **Exp35: 19.5716 at 70.0403%** (Exp21 parent, 20M math; job 5216124, reported 00:30:14), **Exp39: 18.3912 at 35.5898%** (Exp20, 10M; job 5216127, 00:15:13), and **Exp40: 24.8055 at 36.3091%** (Exp20, 30M; job 5216128, 00:43:40). Exp40's task accuracies were arithmetic **43.5%**, GSM8K easy **16.33%**, Python math **35.0%** and MBPP easy **4.4%**. Exp40 remains the **strongest low-compute candidate** at 36.3091% budget. The paired 20M outcomes and their interpretation are compared below.

The completed Exp20 math-only duration series is **0M 12.47 → 10M 18.39 → 20M 22.87 → 25M 23.54 → 30M 24.81 → 35M 23.33 → 50M 17.18 → 100M 12.74**. The Exp05 series is **0M 15.30 → 20M 23.28 → 30M 25.99 → 50M 21.52 → 100M 15.59**. Both are non-monotonic, with **30M best among tested math-only horizons in each lineage**. We conclude this duration search for now, without claiming a global optimum. The 100M coding-subset collapse and alternative explanations are documented above. Independent horizons change the learning-rate schedule, and each condition has only one run.

At the same **20M math-RL token target**, starting SFT→RL scores were Exp20 **12.4697→22.8709 (+10.4012 points)**, Exp05 **15.2996→23.2766 (+7.9769)** and Exp21 **17.6035→19.5716 (+1.9681)**. The strongest pre-RL model did not become the strongest post-RL model, so starting validation score alone was not a reliable predictor in these runs. Different pretraining mixtures and durations confound any explanation of the gain differences.

**Compute allocation:** Exp40 scored **24.8055 at 36.3091%** budget, leaving **63.6909%**. It outscored Exp23A (**23.2766 at 70.0237%**) with **48.15% less cumulative training FLOPs**. Relative to Exp20, it spent only **1.0789 more percentage points of the total budget** and gained **12.3358 score points**, reaching **1.989×** the parent's score. These outcomes show a substantial advantage for the observed allocation choices; Exp20 and Exp23A differ in pretraining mixture and duration, so this is not a controlled allocation comparison or a universal rule.

**Exp41–43 observed:** Exp41 (Exp20 + 25M math) scored **23.5366 at 36.1277%**; Exp42 (Exp20 + 35M) **23.3259 at 36.4855%**; Exp43 (Exp05 + 30M) **25.9916 at 70.3800%**, the **new best overall model**. Their cumulative FLOPs were **1.0838297355641325e18**, **1.0945651039523483e18** and **2.1114013063380465e18**, respectively. Arithmetic/GSM8K-easy/Python-math/MBPP-easy accuracies were **40.5/19.05/33.5/1.10%**, **36.5/17.01/36.5/3.30%** and **27.5/21.77/52.5/2.20%**. Jobs 5216195/5216196/5216197 completed 0:0 in 00:36:30/00:50:37/00:43:35 per team reports; the committed JSONs confirm scores, task accuracies, ledgers and full greedy evaluation. Exp41/42 bracket Exp40 with the same Exp20 SFT parent; Exp43 tests 30M from Exp05. See [the experiment log](EXPERIMENT_LOG.md) for runner names, hypotheses, projected versus actual FLOPs and safeguards.

Mixed 50M versus math-only 50M is **token-matched, not actual-FLOP-matched**: Exp37 used 5.1055e16 versus Exp32's 5.2987e16 RL FLOPs; Exp38 used 5.4188e16 versus Exp33's 5.5559e16. Exp35's 20M references also have different parent mixtures and pretraining durations. Different RL horizons change the fixed RL learning-rate schedule. The potential forgetting mechanism remains a hypothesis until scores, generated answers and repeated runs are examined. Exp36 remains unimplemented and is deprioritized after the 100M math-only results. Runner tags, parent checks, Slurm limits and exact projected FLOPs are in the [experiment log](EXPERIMENT_LOG.md).

### Exp44–48: combining stages and scaling a fixed mixture (prepared; no results)

The next round moves from math-only horizon tuning toward asymmetric math/code RL, a second RL stage, and longer pretraining of the Exp20 mixture. The unchanged official greedy suite will evaluate every final checkpoint; Exp48 also evaluates its SFT checkpoint before RL. Hypotheses are prospective:

| Experiment | Main comparison and question | Planned cumulative training FLOPs | Estimated L40S runtime; reservation |
| --- | --- | ---: | --- |
| Exp44: Exp20 SFT + 20M math/10M code RL | Exp40's 30M math-only target; can code rewards retain coding? | **1.088245e18 (36.2748%)** | ~1–1.5h; 4h |
| Exp45: Exp20 SFT + 25M math/5M code RL | Exp40, Exp41 and Exp44; does less code exposure trade less math accuracy? | **1.088245e18 (36.2748%)** | ~1–1.5h; 4h |
| Exp46: final Exp40 + new 5M code-only RL stage | Exp40; can coding recover after math RL? | **1.094495e18 (36.4832%)** | ~30–60m; 3h |
| Exp47: final Exp43 + new 5M code-only RL stage | Exp43; repeat recovery test from best overall model | **2.116625e18 (70.5542%)** | ~30–60m; 3h |
| Exp48: 5,040-step Exp20 0/30/70 pretrain + original SFT + 30M math RL | Exp20 SFT for pretraining duration; Exp40 final for full recipe; Exp43 final for mixture at similar compute | **2.110662e18 (70.3554%)** | ~6h; 10h |

README §5.5 and the fixed RL CLI permit `--source=rl`: Exp46/47 select the final parent checkpoint by verifying its metadata against the committed official result, inherit the complete pretraining/SFT/first-RL ledger and append a new RL stage. The optimizer and linear learning-rate schedule start fresh, so these are **sequential stages**, not exact optimizer resumes. Exp44/45 independently start from original Exp20 SFT, leaving Exp40 unchanged. The official planner's 1.35 factor gives the forecasts; actual prompt/generation lengths determine RL ledger costs, so token-matched comparisons may differ in FLOPs.

Exp48 uses the original Exp20 mixture and tokenizer without new data preparation. Its projected pre-RL SFT checkpoint costs **2.079321e18 (69.3107%)**; separate SFT and final RL JSONs make the comparisons reviewable. At 5,040 × 512 × 1,024 pretraining tokens, target exposure is about **792.7M FineMath** and **1,849.7M CodeParrot** tokens. Kuma's reported manifest characters imply a rough **0.91–1.52 FineMath** and **2.82–4.69 CodeParrot** passes only under a 3–5 characters/token sensitivity assumption. Exact source-token totals and repetition require the Kuma tokenizer and training logs; CodeParrot repetition may limit generalization. The original SFT usually reaches 85 steps but could stop early on one pass; the measured ledger will determine actual compute. Independent seeds also limit attribution. Exp43 differs from Exp48 in pretraining mixture but has approximately matched duration and projected compute. All five plans are below 3e18 FLOPs. Exp34 remains unimplemented; forgetting and response-format explanations remain hypotheses. Details and runner paths are in the [experiment log](EXPERIMENT_LOG.md).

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
| 1 | Exp43 30M math RL from Exp05 | **25.9916** | 70.3800 | `main` |
| 2 | Exp40 30M math RL from Exp20 | **24.8055** | 36.3091 | `main` |
| 3 | Exp41 25M math RL from Exp20 | 23.5366 | 36.1277 | `main` |
| 4 | Exp42 35M math RL from Exp20 | 23.3259 | 36.4855 | `main` |
| 5 | Exp23A math RL from Exp05 | 23.28 | 70.02 | `main` |
| 6 | Exp29 math RL from Exp20 | 22.8709 | 35.9442 | `main` |
| 7 | Exp23C mixed math/code RL from Exp05 | 21.87 | 70.02 | `main` |
| 8 | Exp38 25M math + 25M code RL from Exp05 | 21.8507 | 71.1170 | `main` |
| 9 | Exp33 50M math RL from Exp05 | 21.5221 | 71.1627 | `main` |
| 10 | Exp35 20M math RL from Exp21 | 19.5716 | 70.0403 | `main` |
| 11 | Exp39 10M math RL from Exp20 | 18.3912 | 35.5898 | `main` |
| 12 | Exp23B code RL from Exp05 | 17.71 | 70.02 | `main` |
| 13 | Exp21 0/50/50, 5,040-step pretraining + original SFT | 17.6035 | 69.3107 | `main` |
| 14 | Exp32 50M math RL from Exp20 | 17.1760 | 36.9963 | `main` |
| 15 | Exp31 100M math RL from Exp05 | 15.5876 | 72.9309 | `main` |
| 16 | Exp05 dense d12, 40/30/30, 5,040 steps | 15.30 | 69.31 | `main` |
| 17 | Exp37 25M math + 25M code RL from Exp20 | 14.8155 | 36.9320 | `main` |
| 18 | Exp18A second original SFT pass | 14.49 | 70.46 | `main` |
| 19 | Exp22 20/40/40, 5,040-step pretraining + original SFT | 14.0351 | 69.3107 | `main` |
| 20 | Exp30 100M math RL from Exp20 | 12.7372 | 38.7705 | `main` |
| 21 | Exp20 dense d12, 0/30/70, 2,520 steps | 12.47 | 35.23 | `main` |
| 22 | Exp07 dense d14, 40/30/30 | 12.37 | 69.28 | `main` |
| 23 | Exp28 random-order SFT control | 12.2051 | 35.2166 | `main` |
| 24 | Exp24 progressive domain curriculum | 11.9696 | 35.2301 | `main` |
| 25 | Exp17 dense d12, 0/50/50, 2,520 steps | 11.95 | 35.23 | `main` |
| 26 | Exp18B math-weighted SFT | 11.87 | 69.31 | `main` |
| 27 | Exp08 dense d16, 40/30/30 | 11.85 | 69.35 | `main` |
| 28 | Exp25 reverse domain curriculum | 11.7837 | 35.2301 | `main` |
| 29 | Exp18D Python-math SFT | 11.74 | 69.31 | `main` |
| 30 | Exp15 dense d12, 20/40/40 | 11.70 | 35.23 | `main` |
| 31 | Exp12 four-expert top-1 MoE | 11.52 | 35.24 | `origin/exp12-moe` |
| 32 | Exp13 eight-expert top-1 MoE | 11.16 | 35.24 | `origin/exp12-moe` |
| 33 | Exp06 dense d14, FineWeb only | 11.15 | 69.28 | `main` |
| 34 | Exp09 dense d12, 40/30/30 short | 10.68 | 35.23 | `main` |
| 35 | Exp16 dense d12, 20/60/20 | 9.97 | 35.23 | `main` |
| 36 | Exp18C no SmolTalk SFT | 9.88 | 68.45 | `main` |
| 37 | Exp18E Python-heavy SFT | 9.16 | 69.31 | `main` |
| 38 | Exp27 hard-to-easy SFT | 9.1107 | 35.2166 | `main` |
| 39 | Exp11 dense d10, 40/30/30 short | 9.08 | 30.50 | `main` |
| 40 | Exp26 easy-to-hard SFT | 8.2633 | 35.2166 | `main` |
| 41 | Exp14 four-expert top-2 MoE | 8.03 | 35.24 | `origin/exp12-moe` |
| 42 | Exp01 dense d12, FineWeb long | 7.54 | 69.31 | `main` |
| 43 | Exp04 SwiGLU d12, FineWeb long | 7.11 | 69.31 | `origin/exp04-swiglu` |
| 44 | Exp02 dense d24/512, FineWeb | 6.32 | 69.32 | `main` |
| 45 | Exp03 dense d8/1024, FineWeb | 6.07 | 69.30 | `main` |
| 46 | Dense d12 baseline, FineWeb short | 6.01 | 35.23 | `main` |

The **best confirmed overall configuration** is `rl:d12_exp43_exp05_math_rl_30m`: Exp05's dense d12/768, 40/30/30 FineWeb/FineMath/CodeParrot pretraining for 5,040 steps and original SFT, followed by 30M math RL tokens and greedy evaluation. It scored **25.9916** at **2.1114013063380465e18 FLOPs (70.3800%)**. Exp40 remains the strongest low-compute candidate at **24.8055** and **1.0892717023308065e18 FLOPs (36.3091%)**. Exp21 remains the strongest observed SFT-only starting model at 17.6035, but its 20M RL run Exp35 scored 19.5716.

## Next research direction: where to spend training compute

The Exp23 results make **greater pretraining compute versus greater RL compute at matched cumulative budgets** the next controlled question. Exp23A adds 2.139e16 RL FLOPs to Exp05 and gains 7.98 validation points, but Exp05 alone used less total compute, so that pair does not isolate allocation. Exp21/22 trained longer than their short-mixture references and use different mixtures from Exp05; their committed results inform the comparison but do not fully control it. A direct follow-up should keep the dense architecture, tokenizer, pretraining mixture, SFT recipe, evaluation and total ledger FLOPs fixed, then allocate the same additional FLOPs either to continued pretraining or to the fixed RL stage. The relative outcome is a **hypothesis**, not yet an observed finding.

## Compute, uncertainty and reproducibility

- **Matched-compute comparisons:** Exp01 vs Exp04 vs Exp05 (~69.31%); Exp06 vs Exp07 (~69.28%); Exp09 vs Exp12–17 and Exp20/24/25 (~35.23–35.24%); Exp05 vs Exp18B/D/E (69.31%); Exp23A/B/C (~70.02%); Exp26/27/28 (**35.2166%** with the same fixed-inventory SFT recipe). Exp20 is contextual for Exp26–28 because its SFT packing and stopping behavior differ. Exp18A, Exp18C, Exp11, and short-versus-long comparisons are not exactly matched. Branch architectures are evaluated under the same official suite, but no independent-seed repeats or confidence intervals were committed. The README notes subset standard error can reach about 3.5 percentage points.
- **Prefill FLOP correction:** Commit `5fa3db6` changed only `nanochat/gpt.py::estimate_prefill_flops` for full-context attention. The old causal-triangle estimate was **7.31% low** against the official math-SDPA FLOP counter at d12/1024; the corrected dense-square count passes the unchanged 5% check. Prior pretraining and SFT ledger budgets use `estimate_flops()`, which did not change, so their reported training budgets remain valid. Previously saved informational inference-FLOP values remain historical; future RL rollout ledgers use the corrected prefill estimate. `nanochat/compute.py` and the official checker were not changed.
- **Storage:** The team reports that `$HOME` is shared between Jed and Kuma **for the same user**, not automatically across teammates. Its repository and `.venv` are at `$HOME/projects/CS433-project2-LLM`; the baseline also has a personal home backup at `~/nanochat_backup/baseline`. The Jed and Kuma `/scratch/$USER/nanochat` directories are **cluster-specific**: Jed's CPU job prepares RL data; a manual `rsync` copies `data/rl/` and manifests to Kuma; Kuma L40S jobs read prepared data/tokenizer and write checkpoints on its scratch. The team directory is `/work/cs-433/RN`, but its quota prevented archiving large checkpoints there. Runners, configs and small result JSONs are versioned in Git. SCITAS describes `/scratch` as temporary high-performance storage with a deletion policy; important checkpoints need a separately verified durable copy. See [SCITAS filesystem guidance](https://scitas-doc.epfl.ch/user-guide/data-management/how-to-use-filesystems/) and [scratch policy](https://scitas-doc.epfl.ch/storage/scratch_fs/).
- **Reproduce:** Select the commit/branch named in the experiment log; use the fixed tokenizer and only catalog data built by `scripts.prepare_data`, with the runner's mixture JSON. Run its isolated pretraining → SFT → `scripts.evaluate` chain (or the Exp18/19/23 checkpoint source specified in its runner). The MoE and SwiGLU code/results live on their respective branches; do not assume those architectures exist on `main`. Preserve manifest fingerprints and checkpoint ledgers, run `scripts.check_flops` on the architecture, and evaluate the final submission with official greedy defaults. The full reproduction runners on the MoE branch also describe dataset/tokenizer preparation; the SCITAS runners reuse prepared scratch data.
- **Operational evidence:** The supplied Kuma logs give pretraining/SFT training times, their peak allocated GPU memory, and Slurm elapsed for completed jobs; the experiment log records them. Exp23A's separate RL training time is known, but Exp23A/B/C peak GPU memory, B/C separate RL training times, RL reward curves and zero-advantage counts are unavailable in the supplied evidence. Exp21/22 scores are committed, but final operational metrics remain unavailable here; Exp19 was not run. Scores are validation-only, on small subsets, with no hidden-test or independent-seed replication.

## Remaining research questions

Will 30M remain the best observed duration under repeated seeds, given the independent learning-rate schedules? At the **same cumulative FLOPs**, is continued pretraining or fixed RL the better next investment? Can mixed RL avoid the observed 100M math-only collapse on coding validation, and do intermediate checkpoints or output formats explain the decline? Can balanced or sequential math/code RL preserve coding performance at longer horizons? Is Exp23A's gain reproducible, and how do reward sparsity and math/code tradeoffs vary with RL tokens? Do MoE routing gains survive repeated seeds and measured memory/throughput costs? Can either domain schedule beat Exp20 across independent seeds with aggregate source shares matched more closely? Would controlling loss-bearing SFT tokens improve on example-weighted mixtures? These remain open until further controlled runs and operational logs are recorded.
