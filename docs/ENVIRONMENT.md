# Reproduction environment and compute

Use **one environment for Qwen3.5-0.8B, Qwen3.5-4B, Llama 3.2 3B Instruct and Llama 3.1 8B Instruct**. All data preparation, text encoding, training, inference, scoring and offline checks share the same [dependency lock](../requirements.txt) and [Python version](../.python-version). No change of environment is required between stages.

| Component | Reproduction setting |
| --- | --- |
| Platform | Linux x86_64, glibc 2.28 or later. Qwen reference host ran Ubuntu 22.04.5 LTS |
| Interpreter | CPython 3.11.15 |
| GPU | One visible BF16-capable GPU. Qwen reference hardware was an A800 PCIe 80 GiB with driver 595.71.05 |
| Compute | PyTorch 2.10.0+cu128, CUDA 12.8, cuDNN 9.10.2.21, Triton 3.6.0 |
| Text and tensors | Transformers 5.18.0, Tokenizers 0.23.3, SafeTensors 0.8.0 |
| Qwen kernels in the shared environment | [FLA](https://pypi.org/project/flash-linear-attention/0.5.2/) and [fla-core](https://pypi.org/project/fla-core/0.5.2/) 0.5.2, [causal-conv1d](https://pypi.org/project/causal-conv1d/1.6.1/) 1.6.1 |
| Data | NumPy 1.26.4, PyArrow 24.0.0 |

## Installation

Prepare a recent NVIDIA driver, CUDA Toolkit 12.8 with `nvcc` and a compatible C++ compiler. If `nvcc` is outside the search path, set `CUDA_HOME` to the toolkit root. Start in the repository root. Run `python3.11 install.py --plan` to inspect the two stages without installing packages.

```sh
python3.11 verify.py --manifest-only
python3.11 -m venv .venv
. .venv/bin/activate
python install.py
python preflight.py
python verify.py
```

[install.py](../install.py) verifies the source manifest before changing the virtual environment. It installs the wheel dependencies from [requirements.txt](../requirements.txt), including the official PyTorch CUDA wheel. It then builds causal-conv1d from the pinned source distribution in that same environment, with build isolation disabled to reuse the installed Torch headers. Both direct downloads have SHA-256 pins. The installer uses two parallel compilation jobs by default. Set `MAX_JOBS=1` if memory is limited. Finish by checking the reported versions with `python preflight.py`.

The preflight checks installed distributions, imports both model families, checks which convolution and gated delta implementations the pinned Qwen module selected, and runs a small BF16 operation. A fallback to another implementation fails the GPU check. Llama uses its own native layers in this same installation. On a preparation or scoring node without a visible GPU, `python preflight.py --no-device` checks packages and model imports only. `python verify.py` exercises CPU fixtures with the reference PyTorch operations.

Obtain local copies of the [registered snapshots](RUNNING.md) and [inputs](DATA.md) before switching to offline mode. Keep Python assertions enabled. Run each fit under a new output path. The CLI requests two Torch CPU threads.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 HF_HUB_OFFLINE=1
```

## Optional feature reuse

By default, training and prediction both encode local text. To encode once and reuse the resulting tensors, run all three commands in the environment above. The feature receipt binds the backbone, ordered menus, dataset, code digest, runtime and tensor checksum. Cached data must stay private. Token K/V and the fitted reader are still built in the main program.

```sh
set -- --size 0.8B --model models/Qwen3.5-0.8B --dataset arena --data data
python -m prt.freeze "$@" --output private/q08-arena
set -- "$@" --features private/q08-arena --output runs/staged/arena
python -m prt train "$@" --plan-queries
python -m prt predict "$@"
python check_reproduction.py runs/staged/arena
```

## Verification scope

This release uses the Qwen joint-training stack throughout. The dependency versions have been checked against the recorded Qwen environment. The Linux wheels were resolved for the target interpreter and the extension source was checksum-verified. Building the extension in a new installation and reproducing full scores in this single environment remain unverified. The Arena timings below were collected under a previous configuration. See [the historical record](REPRODUCIBILITY.md).

## Trainable size

The backbone is frozen. Each seed fits a semantic teacher and a separate final reader per retained cohort. Let `I_q, O_q, I_v, O_v` be the actual input and updated output sizes of the two projections, with the Qwen attention gate excluded from the Q update. The two rank-4 adapters together have `4 × (I_q + O_q + I_v + O_v)` scalars in **each** stage. The teacher adds 256 coordinates for a 16 × 16 map. The reader adds 12 gate and four focus coordinates. The teacher is frozen while the reader trains.

| Backbone | Teacher | Joint reader | Combined per seed and cohort |
| --- | ---: | ---: | ---: |
| Qwen3.5-0.8B | 18,688 | 18,448 | 37,136 |
| Qwen3.5-4B | 41,216 | 40,976 | 82,192 |
| Llama 3.2 3B | 41,216 | 40,976 | 82,192 |
| Llama 3.1 8B | 53,504 | 53,264 | 106,768 |

Counts were checked against the tensor shapes of all 16 full fits. They describe the two adaptive neural stages. Lower-dimensional calibrated components and the earlier reference readout are fitted separately. The history-dependent solves do not create a persistent copy of the backbone. [Run records](../env/runs.csv) give the number of retained cohorts including the final one and all stored tensor elements, including projections, calibration and reference statistics across the three seeds. These totals exclude temporary inner fits.

## Historical resource measurements

Earlier checks used one NVIDIA A800 SXM4 80 GiB per job, CUDA 12.6, Arena, 56 fitting targets, 387 blind queries, 965 unique menus. Each job covers one full ABC fit with all three seeds. The process began with the seven registered JSONL files and the original pretrained weights. A fresh prediction process re-encoded the menus and loaded only that fit. The timer covers CLI execution after importing the runtime. Peak allocation and reservation are measured by PyTorch. RSS is the Linux process high-water mark. See [verification results](REPRODUCIBILITY.md) for agreement.

| Backbone | Phase | Seconds | Allocated GiB | Reserved GiB | Host RSS GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| Qwen3.5-0.8B | Train | 239.78 | 8.57 | 19.27 | 2.86 |
| Qwen3.5-0.8B | Predict | 116.46 | 5.29 | 19.24 | 2.86 |
| Llama 3.2 3B | Train | 264.94 | 22.27 | 36.39 | 5.54 |
| Llama 3.2 3B | Predict | 128.76 | 11.86 | 26.56 | 5.54 |

These four calls total about 0.208 device-hours. They exclude installation, dataset conversion, downloads, scoring and queue time. The measured values are examples, not minimum hardware requirements. An 80 GiB BF16 GPU was used for long-context tasks. The 8B PRISM run stages frozen attention K/V on host RAM. Retaining longer sequences can increase both host and device requirements.

### Historical run records

[env/runs.csv](../env/runs.csv) reports the scope of each recorded three-seed ABC job. The peak is device memory allocated by the measured process, in bytes. It excludes CUDA context memory and reservation overhead.

* `cached_joint_partial` covers the elapsed window from the first saved joint checkpoint to prediction sealing, estimated from file timestamps. Together the eight Qwen windows span 0.281 device-hours. Feature encoding, earlier fits and part of joint fitting precede the first checkpoint.
* `cached_pipeline` covers the successful worker start through prediction sealing for the eight Llama jobs, about 2.103 device-hours, using precomputed features. This includes staging overhead and may include waiting within a worker.

These intervals differ in coverage. They cannot be used to compare backbone speed. A complete compute ledger for exploratory runs, failed attempts and original encoding was not retained. The total project budget is unknown. Do not report the sum of these intervals as total training cost.
