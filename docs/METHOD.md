# Reproduction notes

## What is fitted

Training first fits the PRT reference on the supplied examples, then learns the semantic teachers and joint update using source verification. Each run starts from the pretrained backbone and a new output directory.

| Component | Function | Files |
| --- | --- | --- |
| A | Predict shared comparative utility from the pair in both candidate orders. | [encoder](../prt/encoder.py), [population](../prt/population.py) |
| B | Learn a stable personal departure from population predictions using source-balanced directions and a joint solve. | [model](../prt/model.py), [utility](../prt/utility.py), [fusion](../prt/fusion.py), [linear](../prt/linear.py) |
| C | Match directed history contrasts to a new question, measure extra utility on another observed source, and use the supported evidence in attention and the joint system. | [reader](../prt/reader.py), [evidence](../prt/evidence.py), [bank](../prt/bank.py), [teacher](../prt/teacher.py), [context](../prt/context.py), [joint](../prt/joint.py) |

## Information boundaries

1. [data.py](../prt/data.py) reads training judgments and blind queries separately. The stored index 0 maps to the internal target 1. Seen users may have contributed other labeled events to the shared model. Unseen users must not be in the fit group.
2. A source is a conversation, post or event. For text data the loader merges linked source and whitespace-normalized prompt IDs. Every supervised episode removes the target's complete source before the vote vector or evidence is built. For EnergyBridge, auxiliary historical predictions can see earlier days only.
3. [scopes.py](../prt/scopes.py) and [population.py](../prt/population.py) construct four person folds with further source exclusions. Additional query cohorts are built when ordinary folds would share a held user or prompt. The *global* baseline and global reference readout remain fitted on training data, including registered seen users. The separate reference for verification excludes the recipient and linked sources. This protocol is not equivalent to training the whole model on unseen users only.
4. During fitting, scores for a held training example use inner reference models and teachers fitted without its owner and connected sources. The current vote enters the outer objective after the evidence is fixed. Historical source verification removes the source being predicted. The known vote of that source is used only after both counterfactual predictions exist. The evidence-producing history itself still contributes its legal vote.
5. The label-flip and cohort checks are executable assertions. Keep Python assertions enabled. The prediction writer checks query coverage. The scorer reads outputs only after prediction.

## R640 computation

With frozen backbone weights, the dense pass uses the four layers starting at half depth. The first pass produces full-answer contrasts. For the repeat, the residual halfway between block input and output enters the first three layers of the same block. The fourth attention layer is evaluated with trainable Q/V low-rank factors on cached frozen activations. Qwen preserves its query gate and normalization. Llama uses ordinary full-width query and key projections. Four local slots summarize each candidate. The additional readout keeps two representations of the historical contrast, one derived from the first pass and one from the adapted read. The model retains the original PRT reference.

To test a donor source and slot, physically remove a *different* historical source and predict its choice. Disable the proposed source-slot contribution across all rows of that donor, then solve again. For a held choice y and probabilities p with and without the contribution, credit is the squared error without the contribution minus the squared error with it. A positive total credit is discounted for disagreement and prediction movement. Nonpositive credit gives zero extra transfer. The analogue for a history with fewer than two independent sources is zero. The original reference can still contribute.

For a historical feature matrix X after transfer, the previous contextual system K becomes `K + X Xᵀ`. With the frozen reference right-hand side r and curvature D, the update solves `(I + D (K + X Xᵀ)) c = r`. It uses the same coefficients for the old and new history-to-query terms. A zero X restores the original margin exactly. [test_context.py](../tests/test_context.py) checks the withdrawal arithmetic against explicit reconstruction, including a multi-row source.

### Training schedule

| Stage | Update | Schedule |
| --- | --- | --- |
| Semantic teacher | Rank-4 Q/V factors, 16-dimensional map | 3 epochs, batches of 64, AdamW learning rates 0.0003 and 0.003 |
| Joint reader | New rank-4 Q/V factors alongside the frozen teacher, 12 gate and 4 focus parameters | 2 epochs, batches of 64, AdamW learning rates 0.0003 and 0.01 |
| Both | Gradient norm bound 1, AdamW weight decay 0.01 | Seeds 17, 29, 43 |

The teacher gives equal objective weight to the full support prediction and per-source predictions. The joint loss uses the guided binary cross-entropy plus half the unguided cross-entropy and half the positive excess squared probability error of the guided prediction over the detached unguided error. Both views use the same proposed transfer weights. The unguided view sets only the token cue to zero. The final prediction is the guided one. The history credit estimator is frozen during this update.

`fit.json` records optimizer steps and update norms. The joint gradient check uses the guided endpoint alone and covers the read, transfer rate, Q-up, V-up, focus and gate in that order. A positive gradient verifies a connection and cannot establish an accuracy gain. Training stops if it cannot verify the signal on a fit cohort.
