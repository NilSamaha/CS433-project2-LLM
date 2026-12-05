# CS433 Project 2 experiment log

Evidence checked 2026-12-05: committed `results/*.json` on `main`, `origin/exp04-swiglu`, and `origin/exp12-moe`; runners/configs; Git history; and user-provided Kuma training-log and `sacct` excerpts. **Confirmed** means a committed full `data/val` result. Exp20 and Exp23A/B/C have completed; Exp21/22 were still running in the latest supplied `sacct` snapshot. Their eventual status and scores remain pending. Reported training times and peak allocated GPU memory are tabulated below where logs provide them; unreported values remain unavailable. Slurm elapsed time includes startup, training, SFT and evaluation and is distinct from training time.

Common controls unless stated: fixed 32K tokenizer; context 1024, head dimension 128, window pattern `L`; effective pretraining batch 512; SFT mixture `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1`; official 638-problem validation with one greedy sample, temperature 0, 512 generated tokens maximum. A result's `total_flops` includes pretraining and SFT (and RL if present); the budget is 3e18 FLOPs. Scores and task accuracies below are percentages. Task order is **arithmetic / GSM8K easy / Python math / MBPP easy**. Individual subset sizes are 200 / 147 / 200 / 91; small differences need caution (README §4.3). Source files are the named `runs/<runner>.sh`, `results/<tag>.json`, and any named `configs/mixtures/<mixture>.json`, unless a different branch is specified. Checkpoint source `base`/`sft` and tag are explicit in the runner; the result's `model` field identifies the evaluated checkpoint.

## Confirmed validation results

| Experiment / checkpoint tag | Score | Task accuracies: Ar / GSM / Py / MBPP | Cumulative training FLOPs (% of 3e18) | Evidence branch |
| --- | ---: | --- | ---: | --- |
| Baseline `d12_baseline` | 6.01 | 5.0 / 2.0 / 17.0 / 0.0 | 1.057e18 (35.23%) | `main` |
| Exp01 `d12_exp01_longer` | 7.54 | 1.0 / 8.2 / 21.0 / 0.0 | 2.079e18 (69.31%) | `main` |
| Exp02 `d24_exp02_deep` | 6.32 | 2.5 / 8.2 / 13.5 / 1.1 | 2.080e18 (69.32%) | `main` |
| Exp03 `d8_exp03_wide` | 6.07 | 2.5 / 4.8 / 17.0 / 0.0 | 2.079e18 (69.30%) | `main` |
| Exp04 `d12_exp04_swiglu` | 7.11 | 1.0 / 5.4 / 22.0 / 0.0 | 2.079e18 (69.31%) | `origin/exp04-swiglu` |
| Exp05 `d12_exp05_specialized` | **15.30** | 2.5 / 10.2 / 43.0 / 5.5 | 2.079e18 (69.31%) | `main` |
| Exp06 `d14_exp06_depth` | 11.15 | 2.5 / 10.9 / 29.0 / 2.2 | 2.078e18 (69.28%) | `main` |
| Exp07 `d14_exp07_specialized` | 12.37 | 0.5 / 6.8 / 34.5 / 7.7 | 2.078e18 (69.28%) | `main` |
| Exp08 `d16_exp08_specialized` | 11.85 | 4.5 / 9.5 / 29.0 / 4.4 | 2.080e18 (69.35%) | `main` |
| Exp09 `d12_exp09_reference` | 10.68 | 6.0 / 5.4 / 28.0 / 3.3 | 1.057e18 (35.23%) | `main` |
| Exp11 `d10_exp11_specialized` | 9.08 | 2.5 / 6.8 / 27.0 / 0.0 | 9.151e17 (30.50%) | `main` |
| Exp12 `d12_moe4_specialized` | 11.52 | 4.5 / 7.5 / 33.0 / 1.1 | 1.057e18 (35.24%) | `origin/exp12-moe` |
| Exp13 `d12_exp13_moe8_top1` | 11.16 | 2.0 / 9.5 / 32.0 / 1.1 | 1.057e18 (35.24%) | `origin/exp12-moe` |
| Exp14 `d12_exp14_moe4_top2` | 8.03 | 2.0 / 5.4 / 22.5 / 2.2 | 1.057e18 (35.24%) | `origin/exp12-moe` |
| Exp15 `d12_exp15_balanced` | 11.70 | 3.5 / 10.2 / 32.0 / 1.1 | 1.057e18 (35.23%) | `main` |
| Exp16 `d12_exp16_math_heavy` | 9.97 | 3.0 / 4.1 / 29.5 / 3.3 | 1.057e18 (35.23%) | `main` |
| Exp17 `d12_exp17_full_specialized` | 11.95 | 3.0 / 6.8 / 32.5 / 5.5 | 1.057e18 (35.23%) | `main` |
| Exp18A `d12_exp18a_longer_sft` | 14.49 | 3.0 / 11.6 / 39.0 / 4.4 | 2.114e18 (70.46%) | `main` |
| Exp18B `d12_exp18b_math_sft` | 11.87 | 1.5 / 7.5 / 33.0 / 5.5 | 2.079e18 (69.31%) | `main` |
| Exp18C `d12_exp18c_no_smoltalk` | 9.88 | 16.5 / 3.4 / 18.5 / 1.1 | 2.053e18 (68.45%) | `main` |
| Exp18D `d12_exp18d_python_math` | 11.74 | 2.0 / 4.1 / 36.5 / 4.4 | 2.079e18 (69.31%) | `main` |
| Exp18E `d12_exp18e_python_heavy` | 9.16 | 3.0 / 2.0 / 30.5 / 1.1 | 2.079e18 (69.31%) | `main` |
| Exp18F step 25 `sft:d12_exp05_specialized:25` | 4.94 | 7.0 / 1.4 / 7.0 / 4.4 | 2.055e18 (68.50%) | `main` |
| Exp18F step 50 `sft:d12_exp05_specialized:50` | 14.74 | 5.0 / 8.2 / 42.5 / 3.3 | 2.065e18 (68.84%) | `main` |
| Exp18F step 75 `sft:d12_exp05_specialized:75` | 14.30 | 2.0 / 10.2 / 39.5 / 5.5 | 2.075e18 (69.18%) | `main` |
| Exp20 `d12_exp20_code_heavy` | **12.47** | 2.5 / 10.9 / 31.0 / 5.5 | 1.057e18 (35.23%) | `main` |
| Exp23A `d12_exp23a_math_rl` | **23.28** | 15.0 / 23.8 / 51.0 / 3.3 | 2.101e18 (70.02%) | `main` |
| Exp23B `d12_exp23b_code_rl` | **17.71** | 6.5 / 9.5 / 51.5 / 3.3 | 2.101e18 (70.02%) | `main` |
| Exp23C `d12_exp23c_combined_rl` | **21.87** | 8.5 / 24.5 / 49.0 / 5.5 | 2.101e18 (70.02%) | `main` |

### Measured runtime and GPU memory

The supplied `exp*.log`/`baseline-*.log` excerpts report stage-local training time and `torch.cuda.max_memory_allocated`; the peak column is the larger reported pretraining/SFT peak, **not** node RAM. `sacct` elapsed includes all job stages. Exp23B/C have job elapsed and evaluation time but no separately reported RL training duration or GPU peak.

| Experiment | Pretrain / SFT / RL training | Peak GPU MiB | Evaluation | Slurm elapsed |
| --- | --- | ---: | ---: | ---: |
| Baseline | 139.87m / 4.11m / — | 15,894.21 | 42s | 02:35:56 |
| Exp01 | 285.52m / 4.21m / — | 15,894.21 | 43s | 05:05:27 |
| Exp02 | 327.07m / 4.38m / — | 11,842.25 | 71s | 05:55:30 |
| Exp03 | 265.42m / 4.57m / — | 9,154.68 | 34s | 04:50:05 |
| Exp04 | 303.37m / 4.44m / — | 9,442.02 | 40s | 05:26:15 |
| Exp05 | 281.73m / 4.13m / — | 15,894.21 | 34s | 05:01:33 |
| Exp06 | 276.61m / 4.64m / — | 18,062.28 | 48s | 04:56:28 |
| Exp07 | 280.04m / 4.71m / — | 18,062.28 | 45s | 04:59:35 |
| Exp08 | 280.28m / 5.27m / — | 20,230.35 | 43s | 05:00:10 |
| Exp09 | 141.94m / 4.19m / — | 15,894.21 | 54s | 02:40:02 |
| Exp11 | 121.18m / 3.58m / — | 13,726.51 | 52s | 02:17:43 |
| Exp12 | 276.08m / 8.25m / — | 18,495.37 | 60s | 05:03:07 |
| Exp13 | 284.19m / 8.50m / — | 20,037.12 | 79s | 05:11:36 |
| Exp14 | 276.72m / 8.26m / — | 18,176.28 | 87s | 05:04:27 |
| Exp15 | 141.29m / 4.19m / — | 15,894.21 | 49s | 02:36:03 |
| Exp16 | 139.80m / 4.17m / — | 15,894.21 | 55s | 02:35:21 |
| Exp17 | 139.48m / 4.13m / — | 15,894.21 | 34s | 02:34:14 |
| Exp18A | — / 4.12m + 4.13m / — | 15,894.21 | 34s | 00:13:29 |
| Exp18B | — / 4.08m / — | 15,894.21 | 55s | 00:08:17 |
| Exp18C | — / 0.61m / — | 15,894.21 | 69s | 00:05:15 |
| Exp18D | — / 4.11m / — | 15,894.21 | 42s | 00:07:50 |
| Exp18E | — / 4.16m / — | 15,894.21 | 48s | 00:07:59 |
| Exp18F | evaluation only | unavailable | 64s / 35s / 35s | 00:02:55 |
| Exp20 | 142.65m / 4.21m / — | 15,894.21 | 54s | 02:38:27 |
| Exp23A | — / — / **1,650s** (475 steps, 20M tokens) | unavailable | 55s | 00:28:54 |
| Exp23B | — / — / unavailable | unavailable | 33s | 01:30:48 |
| Exp23C | — / — / unavailable | unavailable | 50s | 01:36:27 |

### Questions, controls, outcomes and follow-ups

- **Baseline:** Can the provided dense d12 recipe be reproduced? FineWeb-only, 2,520 steps; reference is the starter kit, with original SFT and official evaluation. Our recorded 6.01 differs from the README's illustrative 8.87, consistent with the README's warning that independent runs vary. Follow-up: repeat with recorded seeds/logs. Files: `runs/slurm_baseline.sh`, `configs/mixtures/baseline.json`, `results/d12_baseline.json` on `main`.
- **Exp01:** Does doubling FineWeb pretraining to 5,040 steps improve the dense baseline? All other settings held. It reached 7.54 versus 6.01, with roughly twice the pretraining FLOPs; a single run cannot isolate random variation. Follow-up: compare multiple seeds and specialization at the same budget. Files: `runs/slurm_exp01.sh`, `results/d12_exp01_longer.json` on `main`.
- **Exp02:** At Exp01-like compute, does more depth help? d24, width 512, 5,544 FineWeb steps; same tokenizer/SFT/evaluation. Score 6.32, below Exp01's 7.54; depth and width changed together, so the depth effect is confounded. Follow-up: depth sweep at fixed width. Files: `runs/exp02_deep_narrow.sh`, `results/d24_exp02_deep.json` on `main`.
- **Exp03:** At Exp01-like compute, does width help? d8, width 1024, 4,292 FineWeb steps; same tokenizer/SFT/evaluation. Score 6.07; depth and width changed together. Follow-up: intermediate shapes or fixed-width depth sweep. Files: `runs/exp03_shallow_wide.sh`, `results/d8_exp03_wide.json` on `main`.
- **Exp04:** Does a parameter-matched SwiGLU MLP beat squared ReLU? Compared with Exp01's d12, 5,040-step FineWeb recipe on `origin/exp04-swiglu`; SFT/evaluation unchanged. Score 7.11 versus 7.54, insufficient evidence of improvement from one run. The specialized-data follow-up was reserved as Exp10 but postponed. Files: `runs/exp04_swiglu.sh`, `nanochat/gpt.py`, `results/d12_exp04_swiglu.json` on that branch; no main result file.
- **Exp05:** Does pretraining specialization beat more FineWeb at matched compute? Change Exp01's pretraining tokens to **FineWeb/FineMath/CodeParrot 40/30/30**, retain dense d12, 5,040 steps and original SFT. Score 15.30 versus 7.54, driven especially by Python math (43% versus 21%); source mixture is the main designed change, but only one run per condition. Follow-up: mixture and duration ablations. Files: `runs/exp05_specialized.sh`, `configs/mixtures/exp05_specialized.json`, `results/d12_exp05_specialized.json` on `main`.
- **Exp06:** At Exp01-like compute, does d14 width 768 improve FineWeb-only training? 4,432 steps, original SFT. Score 11.15 versus 7.54; depth and training-token count both changed to match FLOPs. Follow-up: specialize d14 (Exp07). Files: `runs/exp06_depth14.sh`, `results/d14_exp06_depth.json` on `main`.
- **Exp07:** Does the Exp05 40/30/30 mix help d14? Change only Exp06's data mix; same d14, 4,432 steps, SFT/evaluation. Score 12.37 versus 11.15. Also below Exp05's 15.30 at similar compute; small differences warrant replication. Files: `runs/exp07_depth14_specialized.sh`, `results/d14_exp07_specialized.json` on `main`.
- **Exp08:** Does d16 width 768 improve specialized pretraining at Exp05-like compute? 3,958 steps, 40/30/30 mix, original SFT. Score 11.85, below Exp05 and Exp07; fewer tokens accompany increased depth. Follow-up: separate depth from token exposure. Files: `runs/exp08_depth16_specialized.sh`, `results/d16_exp08_specialized.json` on `main`.
- **Exp09:** How much specialized performance survives half the Exp05 pretraining? Same dense d12 and 40/30/30, 2,520 steps, original SFT. Score 10.68 at 35.23% versus Exp05's 15.30 at 69.31%; duration and compute differ by design. It is the short-training reference for Exp12–17. Files: `runs/exp09_short_reference.sh`, `results/d12_exp09_reference.json` on `main`.
- **Exp10:** The planned follow-up asked whether Exp04's SwiGLU architecture would benefit from Exp05's specialized pretraining data. It was **deliberately postponed and never launched**; no runner, checkpoint, FLOPs, duration, memory or validation result exists in the inspected repository. A future controlled comparison should keep Exp05's data, schedule and SFT fixed while changing only the MLP variant.
- **Exp11:** Can d10 width 768 use a shorter specialized schedule effectively? Change Exp09 depth 12→10 at 2,520 steps, 40/30/30 and original SFT. Score 9.08; its 30.50% budget is below Exp09's 35.23%, so this is **not compute matched**. Follow-up: scale d10 steps to matched FLOPs. Files: `runs/exp11_depth10_specialized.sh`, `results/d10_exp11_specialized.json` on `main`.
- **Exp12:** Does sparse MoE improve Exp09 at similar active compute? On `origin/exp12-moe`, alternate d12 MLP blocks use four squared-ReLU experts, top-1 sparse routing and load-balancing loss; 2,520 steps, 40/30/30, original SFT. Score 11.52 versus Exp09's 10.68 at ~35.24%; the 0.84-point difference is too small for a strong claim without replication. Follow-up: utilization, throughput and memory logs. Files: `runs/exp12_moe_specialized.sh`, `nanochat/gpt.py`, `results/d12_moe4_specialized.json` on that branch.
- **Exp13:** Would eight top-1 experts improve Exp12 specialization? Same placement, expert width and training recipe; score 11.16 at ~35.24%, below Exp12 by 0.36 points. Supplied logs show 20,037 MiB peak allocated GPU memory and 284.19m pretraining, both above Exp12's 18,495 MiB and 276.08m; routing utilization is still unavailable. Follow-up: recover utilization and detailed throughput traces. Files: `runs/exp13_moe8_top1.sh`, `results/d12_exp13_moe8_top1.json` on `origin/exp12-moe`.
- **Exp14:** Would top-2 routing improve Exp12 at similar active expert matrix work? Four experts with half-width expert MLPs, same placement/data/SFT; score 8.03 at ~35.24%, below Exp12 and Exp09. Width and routing changed together, so the cause is unresolved. Follow-up: isolate routing from expert width. Files: `runs/exp14_moe4_top2.sh`, `results/d12_exp14_moe4_top2.json` on `origin/exp12-moe`.
- **Exp15:** Does a balanced specialized mix improve Exp09? Change only pretraining mix to 20/40/40 FineWeb/FineMath/CodeParrot; d12, 2,520 steps, original SFT. Score 11.70 versus 10.68 at identical recorded FLOPs. Follow-up: repeat and test longer duration (Exp22). Files: `runs/exp15_balanced.sh`, `configs/mixtures/exp15_balanced.json`, `results/d12_exp15_balanced.json` on `main`.
- **Exp16:** Does more FineMath help? Change Exp09's mix to 20/60/20, retaining architecture, schedule and SFT. Score 9.97 versus 10.68 at matched FLOPs; the math-family score also fell, so greater FineMath weight alone did not help in this run. Follow-up: inspect data exposure and replicate. Files: `runs/exp16_math_heavy.sh`, `configs/mixtures/exp16_math_heavy.json`, `results/d12_exp16_math_heavy.json` on `main`.
- **Exp17:** Is general web pretraining needed at 2,520 steps? Change Exp09 mix to 0/50/50, retaining dense d12/SFT/evaluation. Score 11.95, above Exp09 but now below code-heavy Exp20; this does not establish that FineWeb is generally harmful. Follow-up: longer 0/50/50 (Exp21). Files: `runs/exp17_full_specialized.sh`, `configs/mixtures/exp17_full_specialized.json`, `results/d12_exp17_full_specialized.json` on `main`.
- **Exp18A:** Does a second full pass of original SFT help Exp05? Two successive `chat_sft` stages from Exp05 base step 5040, second with `--source=sft`, same mixture/optimizer recipe; tags `d12_exp18a_sft_pass1` then `d12_exp18a_longer_sft`. Score 14.49 versus Exp05's 15.30, with extra SFT FLOPs; pass count and compute change together. Follow-up: checkpoint selection across passes. Files: `runs/exp18a_longer_sft.sh`, `results/d12_exp18a_longer_sft.json` on `main`.
- **Exp18B:** Does math-weighted SFT help Exp05? From the same base checkpoint, mixture `gsm8k:8,mbpp:8,tinygsm:4,smoltalk:1`, maximum 85 steps; other SFT settings unchanged. Score 11.87 at matched recorded FLOPs, below Exp05. Follow-up: narrower weight sweep or format diagnostics. Files: `runs/exp18b_math_sft.sh`, `results/d12_exp18b_math_sft.json` on `main`.
- **Exp18C:** What happens without SmolTalk? Same Exp05 base and SFT settings except `gsm8k:4,mbpp:8,tinygsm:1`; pass exhaustion stopped at about 21 steps despite an 85-step cap. Score 9.88 and only 68.45% cumulative budget, so mixture and SFT compute are confounded; arithmetic rose to 16.5% while code fell. Follow-up: compute-matched repetition if supported without altering the fixed data rules. Files: `runs/exp18c_no_smoltalk.sh`, `results/d12_exp18c_no_smoltalk.json` on `main`.
- **Exp18D:** Can more TinyGSM Python supervision help mathematical reasoning? Same Exp05 base, SFT mix `gsm8k:4,mbpp:8,tinygsm:8,smoltalk:1`, 85 steps. Score 11.74 at matched FLOPs; Python-math 36.5%, arithmetic 2.0%, GSM8K easy 4.1%. Python-formatted solutions do not automatically transfer to the official numeric-answer math tasks. Files: `runs/exp18d_python_math.sh`, `results/d12_exp18d_python_math.json` on `main`.
- **Exp18E:** Would stronger Python specialization help? Same Exp05 base, `gsm8k:1,mbpp:8,tinygsm:16`, no SmolTalk, 85 steps. Score 9.16 at matched FLOPs; code and math both below Exp05. Several weights and SmolTalk presence changed together. Files: `runs/exp18e_python_heavy.sh`, `results/d12_exp18e_python_heavy.json` on `main`.
- **Exp18F:** How early does Exp05 SFT become useful? Evaluate the **same Exp05 lineage**, not new training, at steps 25/50/75 with the official greedy solver and selected-checkpoint ledgers. Scores 4.94/14.74/14.30 versus final step 85's 15.30; step 50 is close to final at lower cumulative FLOPs. No independent seeds. Follow-up: denser checkpoint curve near steps 40–85. Files: `runs/exp18f_intermediate_eval.sh`, `results/d12_exp18f_sft_step{25,50,75}.json` on `main`.
- **Exp20:** Does code-heavy 0/30/70 FineWeb/FineMath/CodeParrot beat Exp17's 0/50/50 at 2,520 steps? Dense d12, 512 batch, original SFT/evaluation unchanged. Score **12.47** versus 11.95 at the same 35.23% budget; family math/code accuracies were **6.69%/18.25%**. This is the best confirmed short-pretraining model. GSM8K easy was 10.9% versus Exp17's 6.8%, while Python math was 31.0% versus 32.5%; one run cannot establish the effect's stability. Follow-up: replicate or compare 0/30/70 at longer duration. Files: `runs/exp20_code_heavy.sh`, `configs/mixtures/exp20_code_heavy.json`, `results/d12_exp20_code_heavy.json` on `main`.
- **Exp23A:** Does math RL improve Exp05 at modest extra compute? Starting independently from `sft:d12_exp05_specialized:85`, fixed RL with 20M math tokens, no code tokens, then official greedy validation. Score **23.28** versus Exp05's 15.30; family math/code accuracies were **19.40%/27.15%**. Arithmetic rose 2.5%→15.0%, GSM8K easy 10.2%→23.8%, and Python math 43.0%→51.0%, while MBPP easy fell 5.5%→3.3%. The result is observational, not an independent-seed estimate. The run completed 475 RL optimization steps in 1,650s, adding **2.139e16 FLOPs**; total **2.100710e18 (70.02%)**, evaluation 55s. Follow-up: repeat and compare more pretraining against more RL at matched cumulative budget. Files: `runs/exp23a_math_rl.sh`, `results/d12_exp23a_math_rl.json` on `main`.
- **Exp23B:** Does code-only RL improve Exp05? Same checkpoint/algorithm/evaluation, 20M code tokens and no math tokens. Score **17.71**, family math/code **8.01%/27.40%**; Python math rose 43.0%→51.5% but arithmetic and GSM8K easy did not gain as much as Exp23A. Actual RL FLOPs **2.120e16**, total **2.100526e18 (70.02%)**; Slurm elapsed 01:30:48, evaluation 33s, separate RL training time and GPU peak unavailable. Follow-up: inspect reward composition and replication. Files: `runs/exp23b_code_rl.sh`, `results/d12_exp23b_code_rl.json` on `main`.
- **Exp23C:** Can a 10M-math/10M-code RL mix improve both families? Same checkpoint/algorithm/evaluation. Score **21.87**, family math/code **16.49%/27.25%**, between A and B overall; GSM8K easy reached 24.5% and MBPP easy 5.5%. Actual RL FLOPs **2.126e16**, total **2.100583e18 (70.02%)**; Slurm elapsed 01:36:27, evaluation 50s, separate RL training time and GPU peak unavailable. Follow-up: repeat and vary the math/code token split at matched actual FLOPs. Files: `runs/exp23c_combined_rl.sh`, `results/d12_exp23c_combined_rl.json` on `main`.

## Postponed or still running

Exp19A–D were implemented but **deliberately not launched**: their non-greedy inference configurations cannot improve the required official greedy submission score. Exp21/22 were running in the latest supplied `sacct` snapshot (jobs 5212339/5212340, both at 03:13:20 elapsed); final scores and memory are pending, not zero.

| Experiment | Research question / hypothesis; reference and controlled variables | Runner, configuration, checkpoint tag; status and follow-up |
| --- | --- | --- |
| Exp19A | Hypothesis: 4-sample voting could improve diagnostic Exp05 inference. `sft:d12_exp05_specialized:85`, temperature 0.7, majority math and visible-test code selection; no new training FLOPs (inherited 2.079e18, 69.31%). | `runs/exp19a_samples4_t07.sh`, `configs/inference/exp19a_samples4_t07.json`, intended `results/d12_exp19a_samples4_t07.json`. **Not launched; score unavailable.** Revisit only for non-official diagnostics. |
| Exp19B | Hypothesis: 8 samples could outperform A. Same checkpoint/methods, temperature 0.7; no new training FLOPs. | `runs/exp19b_samples8_t07.sh`, matching inference JSON, intended `results/d12_exp19b_samples8_t07.json`. **Not launched; score unavailable.** No official-score follow-up from this configuration. |
| Exp19C | Hypothesis: 16 samples could outperform B. Same checkpoint/methods, temperature 0.7; no new training FLOPs. | `runs/exp19c_samples16_t07.sh`, matching inference JSON, intended `results/d12_exp19c_samples16_t07.json`. **Not launched; score unavailable.** No official-score follow-up. |
| Exp19D | Hypothesis: lower temperature could help 8-sample voting. Same checkpoint/methods as B, temperature 0.3; no new training FLOPs. | `runs/exp19d_samples8_t03.sh`, matching inference JSON, intended `results/d12_exp19d_samples8_t03.json`. **Not launched; score unavailable.** No official-score follow-up. |
| Exp21 | Does doubling Exp17's 0/50/50 schedule to 5,040 steps help? Dense d12, original SFT/evaluation. Planned ~2.079e18 (69.31%). | `runs/exp21_full_specialized_long.sh`, reused `configs/mixtures/exp17_full_specialized.json`, tag `d12_exp21_full_specialized_long`, `main`. **Running**; result pending. Follow-up: compare with Exp17 and Exp05, noting budget differences. |
| Exp22 | Does doubling Exp15's 20/40/40 schedule help? Dense d12, original SFT/evaluation. Planned ~2.079e18 (69.31%). | `runs/exp22_balanced_long.sh`, reused `configs/mixtures/exp15_balanced.json`, tag `d12_exp22_balanced_long`, `main`. **Running**; result pending. Follow-up: compare with Exp15 and Exp05. |

Exp19 and Exp21/22 result JSON files were absent from inspected Git refs. Exp23's successful runs imply their required RL manifests (`gsm8k`, `tinygsm`, `mbpp`) were present at training time; their preparation/transfer logs can document the data lineage. See [research summary](RESEARCH_SUMMARY.md) for cross-experiment comparisons and the storage/reproduction record.

**Exp24–28: implemented runners, not launched; no validation result or project checkpoint exists.** Exp20 (`base:d12_exp20_code_heavy:2520`, then original SFT) is the fixed-mixture reference: 0/30/70 FineWeb/FineMath/CodeParrot, score **12.47**, **1.056904e18 FLOPs (35.23%)**. Exp23A remains the best overall model at 23.28 and 70.02%; curriculum benefits remain hypotheses.

| Experiment | Research question, design and control | Runner / measurement |
| --- | --- | --- |
| Exp24 | Hypothesis: progressive code specialization improves on Exp20. Independent dense d12 training: 630 steps FineMath/CodeParrot 50/50, 1,260 at 30/70, 630 at 10/90; original SFT and greedy evaluation. | `runs/exp24_progressive_code.sh`, `configs/curricula/exp24_progressive_code.json`, tag `d12_exp24_progressive_code`. Intended aggregate 30/70 and ~35.23% budget; actual source shares pending. |
| Exp25 | Hypothesis: reversing Exp24's order changes score. Same initialization recipe, 630 at 10/90, 1,260 at 30/70, 630 at 50/50. | `runs/exp25_reverse_code.sh`, `configs/curricula/exp25_reverse_code.json`, tag `d12_exp25_reverse_code`. Exp20 is the constant-mixture reference; actual source shares pending. |
| Exp26 | Hypothesis: easier-to-harder SFT presentation helps. Start independently from **Exp20 base step 2520**, original `gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1` mixture and optimizer recipe. | `runs/exp26_sft_easy_hard.sh`, tag `d12_exp26_sft_easy_hard`. Packed minibatch inventory hash, order hash and difficulty quartiles are logged; result pending. |
| Exp27 | Hypothesis: the reverse SFT order changes score. Exactly Exp26's fixed packed minibatches, optimizer and 85-step horizon, reversing only minibatch order. | `runs/exp27_sft_hard_easy.sh`, tag `d12_exp27_sft_hard_easy`; inventory hash must match Exp26/28. Result pending. |
| Exp28 | Random-order SFT control. Exactly the same packed minibatches and 85-step horizon, shuffled with seed 42. | `runs/exp28_sft_random_control.sh`, tag `d12_exp28_sft_random_control`; inventory hash must match Exp26/27. Result pending. |

Exp24/25 use `--mixture-schedule` in a single `base_train` process: source iterators, optimizer and learning-rate/weight-decay schedules remain continuous. The optional loader tags each packed **training input position** by source and stage, feeds back packed counts to source selection, logs actual shares and rejects aggregate deviation over 2 percentage points. Original no-schedule loading remains available. At 512 × 1,024 tokens/step, each schedule has 1,321,205,760 intended slots: 396,361,728 FineMath and 924,844,032 CodeParrot. These are **domain-order** experiments, not proven difficulty curricula. The team-supplied Kuma manifests report 2,616,340,842 and 1,969,951,548 training characters; exact tokenizer-token counts and realized source epochs remain pending. The checkpoint saves source positions and packed counters but not the document buffer, so a resumed run may not reproduce the exact uninterrupted data stream.

Exp26–28 reuse the built SFT conversations, create the same deterministic packed rows, score training answers with within-family percentiles (GSM8K reasoning/operations; TinyGSM and MBPP Python AST operations/control flow), assign SmolTalk neutral difficulty 0.5, and stratify the dominant task family across fixed minibatches. Only the order of those minibatches changes. Each run prints inventory/order SHA-256 hashes and quarter-level difficulty and family counts, and records them in its checkpoint ledger. SmolTalk has no validated difficulty metric; structural proxies are imperfect and packed rows can contain several examples. Exp28 is the exact ordering control; historical Exp20 SFT (12.47) is contextual because the new fixed minibatch grouping can differ. Official scores, runtime and checkpoint-level hashes on Kuma are pending.
