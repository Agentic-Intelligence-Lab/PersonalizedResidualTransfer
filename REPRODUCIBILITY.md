# What has been verified

This package implements the R640 training and evaluation protocol. A fresh run needs authorized pretrained backbones and paired-comparison data. A zero-data check is available for reviewers without model access. All tests in the archive are local. No evaluation answer is needed for training or for the decision-vector comparison.

## Historical environments

The [shared installation recipe](ENVIRONMENT.md) uses the Qwen joint-training stack for all four backbones. The following records describe the software used to obtain the published reference numbers and the earlier verification runs. No new full fits have been scored under the consolidated installation.

* Archived Qwen fitting and parameter replay used Python 3.11.15, PyTorch 2.10.0+cu128 and Transformers 5.18.0 on an A800 PCIe. Earlier encoders for some Qwen 0.8B Arena and Reddit features used Transformers 5.3.0, Tokenizers 0.22.2 and FLA 0.4.1. Some features were reused across runs.
* The original Llama environment and the two fresh Arena checks used Python 3.12.9, PyTorch 2.7.0+cu126 and Transformers 5.18.0 on an A800 SXM4. Additional dependencies for data conversion and scoring were resolved separately for the software release.
* Earlier CPU fixtures used macOS arm64, Python 3.14.3, PyTorch 2.12.0 and Transformers 5.10.2. These checks exercised the implementation on synthetic inputs.

## Evidence at a glance

| Check | Scope | Outcome |
| --- | --- | --- |
| Earlier CPU environment | Python 3.14.3, macOS arm64 | Unit tests, independent fits, blind reload, scoring and cache integrity checked on small fixtures |
| Registered input conversion | EnergyBridge-Pref, 200 simulated households | All seven prepared inputs matched the registered hashes. The eight source files used for preparation and scoring match both the separate data attachment and the [pinned Git revision](https://github.com/Agentic-Intelligence-Lab/EnergyBridge-Pref/tree/bec03242e07a7d6c66c5940f8b70159b563d8a34). |
| Original full-model parameters | 16 model/dataset files, 48 seed settings | Strict parameter loading, 264 teacher/reader pairs. Previous replay on fixed input features agreed on all 98,364 decisions. See [replay conditions](REPLAY.md). |
| Fresh Llama 3.2 3B Instruct | Arena, cu126, seeds 17/29/43 | Both split digests matched at all three seeds, 1,161 of 1,161 decisions verified. |
| Fresh Qwen3.5-0.8B | Arena, cu126, seeds 17/29/43 | All six split/seed decision digests differed from the stored reference. The number and direction of changed decisions are unknown. |
| Other fresh full-size jobs | Remaining 14 backbone/dataset combinations | No claim of a new end-to-end replay. Use the reference tables and commands below. |

The two fresh checks loaded **only** the original frozen language model and the seven registered Arena inputs in isolated run directories. Each ran a fresh fit with query planning. A second process reconstructed features and used the newly fitted state. No cached PRT features, previous PRT models, prior predictions or test answer files were inputs. Only aggregate digests and resource counters were retained. The checks exercised the inline encoding route. The subsequent packaging changes added an optional feature handoff, input conversion and audit utilities. Those additions received local fixture checks.

The two archived Qwen Arena feature banks differed before PRT fitting. Rechecking the original encoders gave identical token sequences, span boundaries, batch assignments and question order. For the first 24 candidate pairs, the CUDA 12.6 environment reproduced its archived comparison scores exactly. The two banks favored the second candidate on 12 and 13 of those pairs. These are raw backbone comparisons. They do not measure final PRT accuracy. The earlier encoders used different PyTorch, Transformers and convolution and linear attention implementations. Their individual effects have not been isolated. Only split-level decision digests survived the fresh runs, so the exact number of final changes and their effect on accuracy are unknown.

## Verification steps

1. From a clean checkout, run `python verify.py --manifest-only`. This checks files against the internal checksum list. Check the archive checksum from the distribution channel separately, if available.
2. Install the [shared environment](ENVIRONMENT.md) and run `python verify.py`. Use `python verify.py --extended` to exercise both model families, four small layer configurations, feature handoff and host K/V storage. These tests generate their own fixtures and never report paper accuracy.
3. Prepare the real inputs and run training and prediction per [README](README.md). `--plan-queries` is part of the registered replay. The command `python check_reproduction.py runs/0.8B/arena` verifies prediction receipts, then hashes the ordered ABC decisions separately for seen and unseen users at each seed. It exits nonzero on a mismatch. The reference digests come from the archived full-fit metadata. The check reads neither parameters nor answers. It does not compare continuous margins.
4. Independently score authorized predictions using `prt.score`. Run `compare.py` on four score reports to compare the question-weighted totals with [reference.csv](reference.csv). A match of correct counts alone does not establish identical predictions. The script reports deltas for every seed. Preserve discrepancies.
5. For discrepancies, compare input and checkpoint hashes, displayed order, tokenizer, exact source revision, cached-feature receipt, CUDA and optional libraries before examining the fit diagnostics. Do not change the roster, tolerance, decision sign or seed set to match the table.

## Study protocol and interpretation

The registered split contains 2,032 fit targets and 8,197 evaluation targets. Dataset sizes and source versions are in [DATA.md](DATA.md). Fit targets supervise the model. Each test query is accompanied by its legal observed history. Seen users can appear in the fit split. The archived protocol includes query-dependent source purging, using the unlabeled evaluation roster. Report this access if comparing with methods trained before seeing any evaluation inputs.

The evaluation roster had already been used in earlier method exploration, including comparisons of model variants and error patterns. The archived tables describe performance on this reused roster. They are not a new independent holdout. The complete number of exploratory trials and total project compute were not reconstructed. The release fixes the reported recipe, not the full search history. The reference is an audit aid and is never imported by the learner.

R640 fits the three seeds in one invocation. The seeds vary the sampled ordering and learned components described in [METHOD.md](METHOD.md). The frozen backbones and roster are shared. Accuracy is computed separately for each seed. Tables use the arithmetic mean and sample standard deviation over those three measurements. Repeated seeds are not independent samples of users. An unchanged accuracy can coexist with different decisions.

## Scope of the software

The distribution covers the complete PRT method for both Qwen and Llama. It does not implement the other systems in the comparison table. The archive contains no model weights, participant data, evaluation answer files or individual prediction vectors. The input roster and reference predictions are represented by checksums and aggregate counts. Treat features, optimization traces and generated checkpoints as sensitive even when they contain no raw prompts.

## Development and verification

The development process used AI tools for method exploration, implementation, refactoring, tests, documentation and the verification report. The miniature tests use synthetic fixtures. The reported experiments use the original benchmark choices, with no new preference labels generated for this release.
