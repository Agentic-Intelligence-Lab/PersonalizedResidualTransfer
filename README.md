# Personalized Residual Transfer (PRT)

**Which past choices help predict what a person will choose in a new situation?**

Given a pair of candidates and a user's past comparisons, PRT predicts which candidate the user prefers. It estimates a shared preference, learns how the user typically differs from it, and checks whether evidence from one past comparison helps predict a choice from another source before transferring it to a new context.

[Quick start](#quick-start) · [Models](#download-the-models) · [Data](#prepare-the-data) · [Training and evaluation](#train-predict-and-score) · [Method](METHOD.md) · [New datasets](CUSTOM.md) · [中文快速上手](QUICKSTART_ZH.md)

## Quick start

This repository contains the full PRT method. Start with a pretrained Qwen or Llama model and paired choices. The backbone stays frozen. The training command builds the features and fits all PRT parameters from scratch. No prior PRT checkpoints or feature caches are required.

The [reference counts](reference.csv) cover **8,197 test comparisons** across Arena, PRISM, Reddit TL;DR and EnergyBridge-Pref, with four backbones and seeds 17, 29 and 43. See [reproduction evidence](REPRODUCIBILITY.md) for the checks performed and known numerical differences.

Download this repository as a ZIP, extract it and open the directory containing `verify.py` and `prt/`. The directory name does not affect file verification.

Use Linux x86_64, CPython 3.11.15, CUDA Toolkit 12.8 with `nvcc`, and a C++ compiler. Run the commands in a single Bash session from the repository root. [install.py](install.py) installs the locked PyTorch 2.10.0+cu128 wheel and other packages before building the CUDA extension against that exact version. Use this installer for every model. A single `pip install -r requirements.txt` can build the extension against a different Torch version. [Installation details](ENVIRONMENT.md) cover prerequisites and checks.

```sh
python3.11 verify.py --manifest-only
python3.11 -m venv .venv
. .venv/bin/activate
python install.py
python preflight.py
python verify.py
```

On a machine without a visible GPU, use `python preflight.py --no-device` for package and import checks. To keep the example files after the tests, run `python -m tests.portable --keep scratch` in the same environment.

The `tests.portable` example imports a synthetic dataset, trains a small model, loads its parameters for blind prediction and scores the predictions. It uses a random 128-wide decoder. No pretrained weights or private data are needed. Expect `PASS custom import, planned cohorts, training, blind inference and scoring`. Use a fresh path for each run.

For the complete local suite run `python verify.py --extended`. For separate checks of the backbone adapters, run

```sh
python -m tests.tiny --depth 24
python -m tests.tiny --depth 32
python -m tests.tiny --llama --depth 28
python -m tests.tiny --llama --depth 32
```

These CPU checks establish that the training, save and reload paths work on small constructed inputs. Full pretrained evaluation still requires the original models and data. No full-scale accuracy claim follows from a smoke test.

## Download the models

Start online in the activated environment, at the repository root. If you set `HF_HUB_OFFLINE=1` in an earlier session, unset it for the downloads. For the Llama models, accept the relevant Meta terms and authenticate with `hf auth login` first. Keep your credentials outside the project.

| `--size` | Model and revision |
| --- | --- |
| `0.8B` | [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17) |
| `4B` | [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a) |
| `llama-3B` | [Llama-3.2-3B-Instruct](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct/tree/0cb88a4f764b7a12671c53f0838cd831a0843b95) |
| `llama-8B` | [Llama-3.1-8B-Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659) |

Obtain a full snapshot at the listed revision, including tokenizer and chat template. For example, with the [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) in an online environment, execute only the lines for the models you intend to use. Confirm Meta access first. The Llama filter leaves out duplicate original-format weights.

```sh
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir models/Qwen3.5-0.8B
hf download Qwen/Qwen3.5-4B --revision 851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a --local-dir models/Qwen3.5-4B
hf download meta-llama/Llama-3.2-3B-Instruct --revision 0cb88a4f764b7a12671c53f0838cd831a0843b95 --local-dir models/Llama-3.2-3B-Instruct --exclude 'original/*'
hf download meta-llama/Llama-3.1-8B-Instruct --revision 0e9e39f249a16976918f6564b8830bc894c89659 --local-dir models/Llama-3.1-8B-Instruct --exclude 'original/*'
```

Use new, empty model directories. [Qwen file checks](prt/encoder.py) and the [Llama manifest](prt/llama.json) are enforced when loading weights. Keep the Llama tokenizer, license and use policy. The Llama chat date is fixed in the code.

## Prepare the data

For the paper datasets, use the released files and their original order. See [data sources and split rules](DATA.md) for provenance, counts and alternate input layouts. The following commands use the installed Hugging Face client and create a local copy of each pinned Parquet file. Run once from the repository root.

```sh
set -eu
python - <<'PY'
from hashlib import file_digest
from pathlib import Path
import json
from shutil import copyfile

from huggingface_hub import hf_hub_download

sources = json.loads(Path("prt/sources.json").read_text())
for dataset in ("arena", "prism", "reddit"):
    spec = sources[dataset]
    repo = spec["repository"].split("/datasets/")[1]
    dest = Path("raw") / dataset
    dest.mkdir(parents=True, exist_ok=True)
    for split, expected in spec["parquet"].items():
        name = (f"comparisons/{split}/0000.parquet" if dataset == "reddit"
                else f"data/{split}-00000-of-00001.parquet")
        raw = hf_hub_download(repo, name, repo_type="dataset", revision=spec["revision"])
        with open(raw, "rb") as stream:
            if file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"Unexpected file: {repo}/{name}")
        path = dest / f"{split}.parquet"
        if path.exists() or path.is_symlink():
            raise FileExistsError(path)
        copyfile(raw, path)
        print(path)
PY
```

For the 600 electricity comparisons, use the separate **EnergyBridge-Pref** data link in the paper to download the benchmark as a ZIP. Save it as `EnergyBridge-Pref.zip` in the parent directory of the extracted code. Keep the ZIP intact for this step.

The command below locates the 200-household collection even if the ZIP contains an extra directory. It verifies the eight required files before copying them into `raw/energy/`. Only the scoring step uses the answer file. For a text-only run, skip both electricity commands.

```sh
set -eu
python - <<'PY'
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

expected = json.loads(Path("prt/sources.json").read_text())["energy"]["sha256"]
root = Path("raw/energy")
if root.exists():
    raise FileExistsError(root)
with ZipFile("../EnergyBridge-Pref.zip") as z:
    verified = {}
    for name, digest in expected.items():
        matches = [f for f in z.infolist() if f.filename == name or f.filename.endswith("/" + name)]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one copy of {name}")
        data = z.read(matches[0])
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Unexpected file: {name}")
        verified[name] = data
for name, data in verified.items():
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
print(f"Prepared {len(verified)} EnergyBridge-Pref files")
PY
```

Check the eight files against the [source manifest](prt/sources.json) before running the four datasets.

```sh
python - <<'PY'
from hashlib import file_digest
import json
from pathlib import Path

files = json.loads(Path("prt/sources.json").read_text())["energy"]["sha256"]
for name, expected in files.items():
    with (Path("raw/energy") / name).open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"Unexpected EnergyBridge file: {name}")
print(f"Verified {len(files)} EnergyBridge-Pref files")
PY
```

Prepare the registered inputs before training. Use `datasets="arena prism reddit"` below to run only the text datasets. In that case skip the electricity download, its verification and the four-dataset comparison.

```sh
set -eu
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
datasets="arena prism reddit energy"
for ds in $datasets
do
  python -m prt.prepare "$ds" "raw/$ds" data
  python -m prt.check --dataset "$ds" --data data
done
```

## Train, predict and score

Run in the same shell as the preparation step. Set `sizes` to the models you downloaded. For a single experiment, set `sizes=0.8B` and `datasets=arena`. Each combination uses a new directory and trains all three seeds in one invocation. Training reads the registered fitting split, the blind query roster and the permitted histories. The `--plan-queries` flag constructs extra source exclusions for the blind queries. It does not read the scoring answers. See [training protocol](METHOD.md).

```sh
set -eu
sizes="0.8B 4B llama-3B llama-8B"
for size in $sizes
do
  case "$size" in
    0.8B) weights=models/Qwen3.5-0.8B ;;
    4B) weights=models/Qwen3.5-4B ;;
    llama-3B) weights=models/Llama-3.2-3B-Instruct ;;
    llama-8B) weights=models/Llama-3.1-8B-Instruct ;;
    *) exit 1 ;;
  esac
  root="runs/$size"
  for ds in ${datasets:?Set datasets in the preparation step}
  do
    set -- --dataset "$ds" --data data --size "$size" --model "$weights" --output "$root/$ds"
    python -m prt train "$@" --plan-queries
    python -m prt predict "$@"
  done
  for ds in $datasets
  do
    python -m prt.score --run "$root/$ds" --source "raw/$ds" --output "$root/$ds/score.json"
  done
  if [ "$datasets" = "arena prism reddit energy" ]; then
    python compare.py "$root/arena/score.json" "$root/prism/score.json" \
      "$root/reddit/score.json" "$root/energy/score.json"
  fi
done
```

## Outputs and verification

For each experiment look under `runs/<size>/<dataset>/ABC/`. Training writes `weights.pt` and `fit.json`. Prediction checks the input and parameter digests, reloads the new fit and writes `predictions.jsonl` and `predictions.json`. A negative margin selects the second answer. Existing output files are protected against overwriting. Use a fresh directory if you repeat a run.

In `runs/<size>/<dataset>/score.json`, read `groups.all.arms.ABC.mean_pct` and `sd_pp` for the dataset accuracy and sample standard deviation across seeds. Replace `all` with `seen` or `unseen` for the two subsets. The comparison script sums correct counts across the four datasets at each seed, then reports mean accuracy and sample standard deviation over the three seeds. It also reports differences from the [archived counts](reference.csv). The reference is only used after scoring.

To check the ordered decision digests separately from accuracy, run `python check_reproduction.py runs/0.8B/arena` after prediction. A mismatch exits with a nonzero status. See [verification limits](REPRODUCIBILITY.md) for the historical Qwen Arena mismatch. If you already have a compatible PRT parameter archive, [checkpoint inference](CHECKPOINTS.md) is an optional alternative to fresh training.

Full runs retain all answer tokens. Memory depends on sequence length and corpus size. `--offload-kv` stages frozen keys and values on CPU, automatically enabled for 8B PRISM. Use `--no-offload-kv` if all rows fit on the device. Offloading keeps the same precision and token indices, trades device memory for RAM, and can slow the run. It still needs sufficient RAM and GPU memory. The reference environment used high-memory accelerators. Numerical differences may result from PyTorch, kernels, hardware and batch composition. Do not disable checks or truncate the benchmark to force a match.

`python -m tests.kv` compares two fresh CPU fits of a narrow Llama model with direct and staged K/V access. This checks numerical equivalence on the fixture. Device memory and transfer speed require a GPU measurement.

## License

The contributors' original software is available under the [MIT license](LICENSE). See [third-party terms](THIRD_PARTY.md) for external models, data and dependencies and [reproduction notes](REPRODUCIBILITY.md) for the verification scope. Built with Llama. The code requires local model access and does not distribute pretrained or fine-tuned weights.
