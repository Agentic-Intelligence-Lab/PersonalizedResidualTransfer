# Model downloads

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

Use new, empty model directories. [Qwen file checks](../prt/encoder.py) and the [Llama manifest](../prt/llama.json) are enforced when loading weights. Keep the Llama tokenizer, license and use policy. The Llama chat date is fixed in the code.

## Run individual stages

The dataset scripts use the commands below. This example assumes that Arena has already been prepared and that you have installed the pinned Qwen3.5-0.8B files. Run it instead of the corresponding dataset script, or choose a new output path.

```bash
set -euo pipefail
export HF_HUB_OFFLINE=1 PYTHONHASHSEED=0 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
out=runs/0.8B/arena
args=(--dataset arena --data data --size 0.8B --model models/Qwen3.5-0.8B --output "$out")
python -m prt.check --dataset arena --data data
python -m prt train "${args[@]}" --plan-queries
python -m prt predict "${args[@]}"
python -m prt.score --run "$out" --source raw/arena --output "$out/score.json"
```

If a run stopped after saving a valid fit, first check the files and environment. Resume from the missing stage using the same paths. The dataset scripts require a fresh run directory and never resume or overwrite an earlier run.

## Run all four backbones

Prepare all four datasets and download the four models before running this Bash loop. It uses the same inputs for every backbone. The runs are sequential. Choose a fresh parent directory to avoid overwriting a previous run.

```bash
set -euo pipefail
export PRT_RUNS=runs/all
for size in 0.8B 4B llama-3B llama-8B; do
  for ds in arena prism reddit energy; do
    bash "scripts/run_${ds}.sh" "$size"
  done
  python compare.py "$PRT_RUNS/$size"/{arena,prism,reddit,energy}/score.json
done
```

## Outputs and verification

With the default run directory, look under `runs/<size>/<dataset>/ABC/`. Training writes `weights.pt` and `fit.json`. Prediction checks the input and parameter digests, reloads the new fit and writes `predictions.jsonl` and `predictions.json`. A negative margin selects the second answer. Existing output files are protected against overwriting. Use a fresh directory if you repeat a run.

If you set `PRT_RUNS`, replace `runs/` below with the directory you chose. In `runs/<size>/<dataset>/score.json`, read `groups.all.arms.ABC.mean_pct` and `sd_pp` for the dataset accuracy and sample standard deviation across seeds. Replace `all` with `seen` or `unseen` for the two subsets. The comparison script sums correct counts across the four datasets at each seed, then reports mean accuracy and sample standard deviation over the three seeds. It also reports differences from the [archived counts](../reference.csv). The reference is only used after scoring.

To check the ordered decision digests separately from accuracy, run `python check_reproduction.py runs/0.8B/arena` after prediction. A mismatch exits with a nonzero status. See [verification limits](REPRODUCIBILITY.md) for the historical Qwen Arena mismatch. If you already have a compatible PRT parameter archive, [checkpoint inference](CHECKPOINTS.md) is an optional alternative to fresh training.

Full runs retain all answer tokens. Memory depends on sequence length and corpus size. `--offload-kv` stages frozen keys and values on CPU, automatically enabled for 8B PRISM. Use `--no-offload-kv` if all rows fit on the device. Offloading keeps the same precision and token indices, trades device memory for RAM, and can slow the run. It still needs sufficient RAM and GPU memory. The reference environment used high-memory accelerators. Numerical differences may result from PyTorch, kernels, hardware and batch composition. Do not disable checks or truncate the benchmark to force a match.

`python -m tests.kv` compares two fresh CPU fits of a narrow Llama model with direct and staged K/V access. This checks numerical equivalence on the fixture. Device memory and transfer speed require a GPU measurement.
