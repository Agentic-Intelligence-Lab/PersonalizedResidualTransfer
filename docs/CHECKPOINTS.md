# Inference with a saved PRT checkpoint

The standalone source tree can train PRT without an older checkpoint. This page is for readers who already have a compatible R640 parameter archive. No such archive is required or included. The frozen language models and the datasets must be obtained separately. See [model downloads](RUNNING.md) for backbone files and [DATA.md](DATA.md) for input preparation and scoring requirements.

## Package layout

Place the extracted `weights/` directory in the repository root alongside `prt/` and `tests/`. Run the commands below from that root. The parameter archive contains `weights/index.json` and 16 SafeTensors files. Each file is specific to one backbone and benchmark, with three seed branches in order 17, 29 and 43. Use an empty run directory for each experiment.

The example below checks the file digests, tensor types and layer shapes on CPU. It loads both sets of low-rank parameters into their modules with strict key checking. It does not load the backbone or calculate accuracy.

```sh
python -m prt.archive weights
```

## Direct prediction

Once the authorized source data have been prepared, the following command loads the saved PRT parameters. It requires a CUDA device with BF16 support. It reconstructs the frozen features from the local pretrained files.

```sh
python -m prt predict --bundle weights \
  --dataset arena --data data --size 0.8B --model models/Qwen3.5-0.8B \
  --output replay/0.8B/arena
```

For all 16 combinations, set the model paths in the following command to the local snapshot directories. Use a new output root if the individual example has already run.

```sh
set -eu
for size in 0.8B 4B llama-3B llama-8B; do
  case "$size" in
    0.8B) base=models/Qwen3.5-0.8B ;;
    4B) base=models/Qwen3.5-4B ;;
    llama-3B) base=models/Llama-3.2-3B-Instruct ;;
    llama-8B) base=models/Llama-3.1-8B-Instruct ;;
  esac
  for ds in arena prism reddit energy; do
    python -m prt predict --bundle weights --model "$base" --size "$size" \
      --dataset "$ds" --data data --output "replay-all/$size/$ds"
  done
done
```

When using a feature directory rebuilt by `prt.freeze`, add `--features PATH` to prediction. See [the shared GPU environment](ENVIRONMENT.md) and the [cross-environment verification limits](REPRODUCIBILITY.md).

The input tree includes the registered fit split and the evaluation histories and blind target menus. The fit records are needed to reconstruct the source exclusions and feature ordering. This path performs no optimization. It reads no evaluation answers. New users and modified datasets require their own fits.

The loader checks that each group of query keys matches its training exclusion scope. It recomputes the margins, writes predictions and then compares the SHA-256 digests of ordered choice vectors with the saved digests for both splits and each seed. A negative margin selects the second candidate. A zero margin selects the first. A mismatch exits with an error and leaves `ABC/agreement.json` for diagnosis. The digests cannot be used as a prediction lookup table.

## Accuracy

With the registered answer sources, run the scorer *after* prediction. The model-facing EnergyBridge data alone do not contain the scoring key.

```sh
set -eu
for size in 0.8B 4B llama-3B llama-8B; do
  dir="replay-all/$size"
  for ds in arena prism reddit; do
    python -m prt.score --run "$dir/$ds" --source "raw/$ds" --output "$dir/$ds/score.json"
  done
  python -m prt.score --run "$dir/energy" --source raw/energy \
    --output "$dir/energy/score.json"
  python compare.py "$dir/arena/score.json" "$dir/prism/score.json" \
    "$dir/reddit/score.json" "$dir/energy/score.json"
done
```

## Included parameters and validation scope

Each file stores the population comparison and personal utility coefficients, the three readout vectors, the reference models for the original cohorts, and each cohort's teacher, projection, normalization, verification head and final Q/V update. Arena and EnergyBridge have five serving groups. PRISM and Reddit each require a sixth group for source exclusion. Membership is reconstructed from the registered inputs.

The original implementation kept some quantities in memory. The additional exclusion fits for PRISM and Reddit and the Llama verification heads were reconstructed once with the original fit-only routines and included in the parameter files. The main and teacher weights came directly from the frozen experiment. The index and digests cover the actual exported tensors. The parameter files do not contain optimizer state, user-to-fold maps, examples, answers, token caches, per-query predictions or base language model weights.

The verification report distinguishes the CPU load check from the GPU replay. The GPU check used the registered frozen features in place of re-encoding every prompt. It compared every hard decision with the frozen reference in its original order without reopening the answer keys. It did not test a fresh download, full raw-text re-encoding or a new fit of all 48 runs. Differences in floating-point kernels, tokenizer versions or batch construction can affect scores close to a tie.
