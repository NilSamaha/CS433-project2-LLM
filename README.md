# Compute Allocation and Skill Retention in Language Models for Math and Code

Team RN · EPFL CS-433 Machine Learning, Project 2

We train language models from scratch for mathematics and Python programming under a **3 × 10¹⁸ FLOP training budget per submitted model**. Our study examines pretraining data allocation, SFT learning-rate schedules, and the effect of successive math and code RL stages.

[Read the report](report/main.pdf) · [Results index](results/index.csv) · [Course handout](project_description_BuildYourOwnLLM.pdf)

## Results

Validation uses the fixed course solver on 638 problems. The overall score is the equally weighted mean of Arithmetic, GSM8K Easy, Python Math, and MBPP Easy accuracy.

| Checkpoint | Overall accuracy | Training FLOPs | Budget used |
|---|---:|---:|---:|
| Reproduced course baseline | 6.01% | 1.057 × 10¹⁸ | 35.23% |
| Exp86, audited fallback | 41.16% | 2.102 × 10¹⁸ | 70.08% |
| Exp94, leading submission candidate | **41.52%** | **2.103 × 10¹⁸** | **70.11%** |

These are original validation results. Exp94 adds a 1M-token math RL stage to Exp86. Its 0.36-point gain is inconclusive under validation uncertainty. Final selection awaits the Exp94 integrity review and completion of the fresh reproduction run.

Our main observations are as follows.

- The nominal 30% FineMath / 70% CodeParrot mixture performed best in the fixed-compute mixture sweep. FineMath supplied about 52% of actual packed tokens in the measured seed-123 runs.
- Higher SFT validation accuracy did not reliably predict higher accuracy after RL. A paired comparison fixed the starting checkpoint and all 50 updates of packed training data while varying the learning-rate horizon.
- Math and code RL stages changed the balance between tasks. Longer training did not consistently improve the final validation score.

See the report for controls, negative results, uncertainty, and the exploration-compute estimate.

## Installation

Use Python 3.10 or later and [uv](https://docs.astral.sh/uv/). Run commands from the repository root.

```bash
uv sync --locked --extra gpu
source .venv/bin/activate
```

Full reproduction requires a CUDA GPU with enough memory for a device batch of 32, such as an NVIDIA L40S 48 GB or A100 80 GB. Allow approximately 60 GiB of additional storage. A single L40S run is estimated at 7–10 hours, including data preparation, with variation from downloads and hardware throughput. Obtain a GPU allocation before launching on a cluster.

The standard data pipeline and environment setup require network access. The final evaluation package must also work in the course's offline evaluation environment.

## Reproduce Exp94

Set `NANOCHAT_BASE_DIR` to a fresh, empty directory on a sufficiently large disk.

```bash
NANOCHAT_BASE_DIR=/path/to/fresh/nanochat-exp94 \
NPROC=1 bash runs/experiment.sh
```

The runner prepares catalog data, trains the fixed tokenizer, reconstructs the first 50 original-loader SFT data steps on CPU, builds the Exp83 Control packing plan, and trains the following stages.

| Stage | Recipe |
|---|---|
| Pretraining | Dense d12, width 768, six heads of dimension 128, context 1024, initialization seed 123, 5,040 updates |
| Pretraining mixture | FineMath / CodeParrot with nominal token weights 30/70 |
| SFT | 50 updates, batch 512, device batch 32, Exp83 Control packing, inherited pretrained optimizer |
| RL 1 | 30M math tokens |
| RL 2 | 2.5M code tokens |
| RL 3 | 2.5M math tokens, producing the Exp86 recipe |
| RL 4 | 1M math tokens, producing the Exp94 recipe |

Each RL invocation starts its own fixed optimizer and learning-rate schedule. Token targets can be exceeded by the last update. The runner evaluates the final checkpoint, packages it, and evaluates the package again.

Pretraining and SFT use one process to preserve packing and optimizer inheritance. `NPROC` controls RL and accepts 1, 2, 4, 8, or 16. Both final evaluations use one process and the official default batching. Use `NPROC=1` to match the historical single-GPU recipe.

Outputs are written under `$NANOCHAT_BASE_DIR`.

- `base_checkpoints/`, `chatsft_checkpoints/`, `chatrl_checkpoints/` contain the trained models and metadata.
- `reproduction/` contains the generated census, prefix replay, packing plan, and validation results.
- `submission/` contains the generated delivery package.

A completed run still needs comparison with the original candidate's data fingerprints, recipe, compute ledger, and validation results. The runner verifies that the newly trained checkpoint and its packaged copy agree. GPU results can vary across hardware and process counts.

## Evaluate and package a saved checkpoint

Point `NANOCHAT_BASE_DIR` at the cache containing the checkpoint and prepared data. The original Exp94 is `rl:d12_exp94_exp86_math_rl_1m:27`. A fresh reproduction resolves its own final RL step.

```bash
export NANOCHAT_BASE_DIR=/path/to/existing/nanochat

CUDA_VISIBLE_DEVICES="" python -m scripts.check_flops \
  --depth 12 --head-dim 128 --max-seq-len 1024 --window-pattern L

python -m scripts.evaluate \
  --model rl:d12_exp94_exp86_math_rl_1m:27 \
  --output results/exp94_validation.json

python -m scripts.make_submission \
  --model rl:d12_exp94_exp86_math_rl_1m:27 \
  --runner runs/experiment.sh \
  --data-card configs/exp94_data_card.json \
  --out /path/to/new/submission

python -m scripts.evaluate --submission /path/to/new/submission
```

Confirm that packaging reports no data warnings, source descriptions and team details are complete, and the official evaluation reports `OK, within budget`. Submit one selected checkpoint with its tokenizer, ledger, data manifest, data card, runner, and submission manifest, together with the corresponding tagged code revision and report.

## Report and experimental evidence

The report source, bibliography, figure sources, and derived tables are in `report/`. The compact ledger excerpts used by Figure 3 are in `report/evidence/`. Official validation JSONs, including negative results, are in `results/`; `results/index.csv` provides a lookup table.

Rebuild the numerical figure inputs with Python's standard library.

```bash
python3 -B report/plot_figure1.py --csv-only
python3 -B report/plot_figure2.py --csv-only
python3 -B report/plot_figure3.py --data-only
python3 -B report/exploration.py
```

`exploration.py` uses the recorded Git history and experiment branches to reconstruct the documented compute subtotal. Use a full clone containing those commits. Its output distinguishes recorded increments and estimates from rounded logs. The project-wide total remains subject to reconciliation of missing or repeated runs.

With [Tectonic](https://tectonic-typesetting.github.io/) installed, omit the figure scripts' data-only flags to rebuild their PDFs. Build the paper with the supplied course template files.

```bash
cd report
tectonic main.tex
```

Additional SFT/RL diagnostics can use privately archived records through their explicit input options. Default figure generation uses the public evidence included here. Raw diagnostic outputs and internal research notes are preserved in a private archive outside the repository.

## Code structure

| Path | Purpose |
|---|---|
| `nanochat/` | Transformer, data loading, checkpoint handling, compute accounting, generation, and SFT packing |
| `scripts/base_train.py` | Pretraining |
| `scripts/chat_sft.py` | SFT and controlled training-exposure options |
| `scripts/chat_rl.py` | Fixed course RL implementation |
| `scripts/prepare_data.py`, `scripts/tok_train.py` | Standard catalog data and tokenizer preparation |
| `scripts/evaluate.py`, `scripts/check_flops.py`, `scripts/make_submission.py` | Evaluation, FLOP verification, and packaging |
| `scripts/exp*.py` | Experiment preparation and verification helpers, including dependencies of the final recipe |
| `runs/experiment.sh` | Complete Exp94 reproduction |
| `runs/baseline.sh`, `runs/smoke_cpu.sh` | Course baseline and setup smoke test |
| `runs/exp*.sh`, `configs/` | Experimental recipes and configurations |
| `tasks/`, `solvers/`, `data/val/` | Course task definitions, fixed solver, and validation suite |
| `tests/` | Training-data, accounting, and orchestration regression tests |

To run the focused reproduction tests in an installed environment, use `python -B -m unittest tests.test_experiment_runner tests.test_sft_token_census tests.test_exp83_refinement`.

## Attribution

This project builds on the [CS-433 course starter](https://github.com/epfml/CS433-project-build-your-own-llm), revision `a5c7c4a`, adapted from Andrej Karpathy's [nanochat](https://github.com/karpathy/nanochat). The original MIT license is retained in `LICENSE`. The course handout defines the submission rules. Dataset and research references, as well as the AI-assistance disclosure, appear in the report.
