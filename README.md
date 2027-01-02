# Personalized Residual Transfer (PRT)

**Which past choices help predict what a person will choose in a new situation?**

PRT predicts a user's preference between two candidates. It first estimates how people generally compare the pair, then learns how this user tends to differ from the group. Before transferring a past preference to a new context, PRT tests whether the evidence helped predict the user's choice on another source. See [the method and its implementation](docs/METHOD.md).

[Quick start](#quick-start) · [Data](#prepare-the-data) · [Reproduce the results](#reproduce-the-results) · [New datasets](docs/CUSTOM.md) · [中文指南](QUICKSTART_ZH.md)

## Quick start

Download this repository as a ZIP, extract it and open the directory containing `verify.py` and `prt/`. All commands below use Bash from that directory. Training fits the complete PRT model from scratch on a frozen Qwen or Llama backbone. No prior PRT checkpoints or feature caches are needed.

### Install

Use Linux x86_64, CPython 3.11.15, CUDA Toolkit 12.8 with `nvcc`, a C++ compiler and a BF16-capable GPU. The installer builds the extension against the pinned PyTorch version. See [environment and memory requirements](docs/ENVIRONMENT.md) before launching a large model.

```bash
python3.11 verify.py --manifest-only
python3.11 -m venv .venv
. .venv/bin/activate
python install.py
python preflight.py
python verify.py
```

The last command trains a small model on synthetic inputs, saves its parameters, reloads them for prediction and scores the output. This checks the workflow without downloading models or data. On a machine without a visible GPU, use `python preflight.py --no-device` for import checks.

### First run on Arena

Download one pinned backbone, prepare Arena and run the full method. The first two commands need network access unless you already have the files locally.

```bash
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/Qwen3.5-0.8B
bash scripts/prepare_data.sh arena
bash scripts/run_arena.sh 0.8B
```

Open `runs/0.8B/arena/score.json`. Under `groups.all.arms.ABC`, `mean_pct` gives mean accuracy in percent and `sd_pp` gives the sample standard deviation in percentage points. The same report includes seen and unseen users. See [other model downloads](docs/RUNNING.md) for Qwen3.5-4B and Llama Instruct, including access requirements.

## Prepare the data

Run the preparation command once per dataset, or use `bash scripts/prepare_data.sh all` after obtaining the electricity benchmark. The script verifies existing files, fetches missing text data at [pinned revisions](prt/sources.json), converts them to training inputs and blind queries, and checks user and source boundaries. See [data formats and split rules](docs/DATA.md).

For EnergyBridge-Pref, download the benchmark ZIP from the separate data link in the paper. Save it as `../EnergyBridge-Pref.zip` or set `ENERGY_ZIP` to its absolute path. The script verifies the eight required files from the 200-household benchmark. The larger household pool overlaps with the evaluation set and must not be added to training.

## Reproduce the results

Each row below runs all three seeds (17, 29 and 43) for one backbone. Replace `0.8B` with `4B`, `llama-3B` or `llama-8B` after [downloading that model](docs/RUNNING.md). If you completed the quick start, the Arena result for 0.8B is already available.

| Dataset | Test pairs | Prepare inputs | Train, predict and score |
| --- | ---: | --- | --- |
| Arena | 387 | `bash scripts/prepare_data.sh arena` | `bash scripts/run_arena.sh 0.8B` |
| PRISM | 5,210 | `bash scripts/prepare_data.sh prism` | `bash scripts/run_prism.sh 0.8B` |
| Reddit TL;DR | 2,000 | `bash scripts/prepare_data.sh reddit` | `bash scripts/run_reddit.sh 0.8B` |
| EnergyBridge-Pref | 600 | `bash scripts/prepare_data.sh energy` | `bash scripts/run_energy.sh 0.8B` |

Use `bash scripts/run_prism.sh 4B --dry-run` to inspect the commands without a GPU. The scripts read models under `models/` and write to `runs/<size>/<dataset>/`. Set `PRT_MODELS` or `PRT_RUNS` to change either parent directory. Existing run directories are protected.

Training uses the fitting split, legal histories and the unlabeled evaluation roster. The `--plan-queries` flag determines which sources to exclude. Scoring reads the evaluation answers separately after prediction. See [information boundaries](docs/METHOD.md#information-boundaries) and [individual stages or all 16 runs](docs/RUNNING.md#run-individual-stages).

### Reference results

Accuracy (%) of the full method, reported as mean ± sample standard deviation across the three seeds. The pooled score weights all 8,197 comparisons equally within each seed. These values come from [archived correct counts](reference.csv).

| Backbone | Arena | PRISM | Reddit TL;DR | EnergyBridge-Pref | Pooled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | 60.72 ± 0.00 | 60.90 ± 0.04 | 63.77 ± 0.08 | 71.50 ± 0.17 | 62.36 ± 0.02 |
| Qwen3.5-4B | 67.36 ± 0.15 | 62.19 ± 0.04 | 67.87 ± 0.08 | 73.61 ± 0.10 | 64.66 ± 0.01 |
| Llama-3.2-3B-Instruct | 62.27 ± 0.00 | 60.99 ± 0.07 | 67.70 ± 0.13 | 73.67 ± 0.00 | 63.62 ± 0.02 |
| Llama-3.1-8B-Instruct | 61.93 ± 0.15 | 61.19 ± 0.07 | 68.68 ± 0.15 | 70.83 ± 0.17 | 63.76 ± 0.02 |

After running all four datasets for the same backbone, compare your results with the archived counts. To check the individual decisions separately, use `check_reproduction.py`.

```bash
python compare.py runs/0.8B/{arena,prism,reddit,energy}/score.json
python check_reproduction.py runs/0.8B/arena
```

A fresh Qwen3.5-0.8B run on Arena under CUDA 12.6 produced different decision hashes. Its effect on accuracy is unknown. See [verification scope and known differences](docs/REPRODUCIBILITY.md) for the original environments, evaluation protocol and limits of the checks.

## License

The original software is released under the [MIT license](LICENSE). See [third-party terms](THIRD_PARTY.md) for models, data and dependencies. Built with Llama. Obtain the pretrained models from their providers. This repository does not distribute model weights.
