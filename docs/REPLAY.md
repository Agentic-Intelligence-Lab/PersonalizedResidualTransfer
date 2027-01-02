# R640 checkpoint replay

The 16 full-method checkpoint files cover four backbones, four datasets and seeds 17, 29 and 43. [Per-run results](../replay.csv) list the archived correct counts, split-level decision disagreements and maximum absolute margin differences. [Loading instructions](CHECKPOINTS.md) explain how to replay and score a run.

| Backbone | Correct at 17 | Correct at 29 | Correct at 43 | Mean accuracy ± sample SD (%) | Changed decisions |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.8B | 5113 | 5110 | 5113 | 62.364 ± 0.021 | 0 / 24,591 |
| 4B | 5299 | 5301 | 5300 | 64.658 ± 0.012 | 0 / 24,591 |
| llama-3B | 5215 | 5216 | 5213 | 63.617 ± 0.019 | 0 / 24,591 |
| llama-8B | 5225 | 5226 | 5228 | 63.759 ± 0.019 | 0 / 24,591 |

Each seed is evaluated on 8,197 comparisons pooled across Arena (387), EnergyBridge (600), PRISM (5,210) and Reddit (2,000). Repeated seeds and different backbones use the same questions. The standard deviation describes variation across seeds.

All 98,364 binary decisions agree with their original counterparts. The largest absolute margin difference was 1.51395798e-05. Correct counts were cross-checked against the original score reports and the per-seed table. The verification used no evaluation labels.

The replay used the original frozen input features, the local pretrained backbones and the original full-method inference modules before release packaging. The tensor names, types, dimensions and bytes in each replay were verified against the exported SafeTensors contents. Verification covered readout, source isolation, contextual updates and final decisions. The cached features and the original data adapter preceded these steps. This archived replay starts after encoding. For the separate from-text Arena checks, including the Qwen cross-environment discrepancy, see [the current review](REPRODUCIBILITY.md).

The saved files contain the full ABC method. Training on a new dataset requires a fresh fit. No base model, raw records, membership lists, gold labels or prediction vectors are distributed.
