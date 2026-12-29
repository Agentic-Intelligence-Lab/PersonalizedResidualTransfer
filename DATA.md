# Preparing the inputs

Training without the optional query plan reads three fit files per dataset. With `--plan-queries`, it additionally reads the four model-facing evaluation files to determine source exclusions and extract frozen features. Evaluation target answers are never supplied to training. All commands use local files. Model weights, individual records, household choices and evaluation answers are excluded from this distribution.

## Source conversions

Source revisions and Parquet hashes are in [sources.json](prt/sources.json). The converter verifies the three text datasets against their raw file hashes and checks all seven resulting files for each dataset against [inputs.json](prt/inputs.json) before writing. It preserves the published comparison order and creates no evaluation answer file.

| Dataset | Local source files | Training targets | Seen queries | Unseen queries |
| --- | --- | ---: | ---: | ---: |
| [Arena](https://huggingface.co/datasets/MichaelR207/chatbot_arena_personalized_0125/tree/636706aac659eb8da30c8e687ea22208eddc830f/data) | train.parquet, validation.parquet, test.parquet | 56 | 103 | 284 |
| [PRISM](https://huggingface.co/datasets/MichaelR207/prism_personalized_0125/tree/a03cab5122c397f1307ed092423a05732cc2aa93/data) | train.parquet, validation.parquet, test.parquet | 1,216 | 2,177 | 3,033 |
| [Reddit TL;DR](https://huggingface.co/datasets/openai/summarize_from_feedback) | train.parquet, validation.parquet | 400 | 1,000 | 1,000 |
| EnergyBridge | Household text, history links and seven observed days per household | 360 | 360 | 240 |

For Arena and PRISM, rename each single shard from `<split>-00000-of-00001.parquet` to `<split>.parquet`. The author release contains chosen and rejected texts. Preprocessing places the texts in the registered A/B order and discards evaluation choices. Only the outer training shard contributes to fitting. Inner training rows supply histories and inner validation rows supply targets. The outer validation users are excluded.

For Reddit, use the comparisons files at [the pinned conversion revision](https://huggingface.co/datasets/openai/summarize_from_feedback/tree/a4d82a1068e43c8edee69c452a7e763722bd5496/comparisons), under `comparisons/<split>/0000.parquet`. Rename the two files as shown above. Sampling uses seed 42 and removes repeated and overlapping posts. Each of 20 seen workers contributes 20 history items and 20 fitting targets. The other 20 workers supply no fitting targets. Test comparisons come from valid2.

### EnergyBridge-Pref

Use the **200-household** collection at [the pinned EnergyBridge-Pref revision](https://github.com/Agentic-Intelligence-Lab/EnergyBridge-Pref/tree/bec03242e07a7d6c66c5940f8b70159b563d8a34). The 1,000-household pool overlaps with this collection. Do not use it as additional training data. The [README](README.md#prepare-the-data) shows how to obtain and verify the inputs.

* Place the files at `raw/energy/` with the layout below. The eight individual file digests in [sources.json](prt/sources.json) apply to both a Git checkout and an authorized local copy.
* If you have the separate `EnergyBridge-Pref.zip` attachment with SHA-256 `d0cd110370654557ac830ee14115424727fac31d0a8dd3c52d623dcb56d41ac5`, extract it and move the inner `EnergyBridge-Pref/` directory to `raw/energy/`. GitHub-generated ZIP files have a different archive checksum. Verify the individual files in either case.
* `prt.prepare` reads `data/EnergyBridge-Pref/` only. The 1,400 observed choices cover days 1–7. Days 1–4 form the fit history and days 5–7 supply the 360 training targets from 120 seen households. Each of 200 households has seven legal historical observations for the day 8–10 queries. Each prediction targets one of those three days. They do not reveal their answers to one another.
* Keep `answers/` outside the training environment if possible. Only the scoring command needs it. The official table contains all ten days. The scorer checks its pinned hash, aligns every household, day and key, verifies the history votes, then scores only the final 600 queries. It does not export the answer table. The aggregate research survey and the pool are unused.

```text
raw/energy/
  data/EnergyBridge-Pref/
    history_choices.parquet
    seen/{history_text,history_map,test}.parquet
    unseen/{history_text,history_map,test}.parquet
  answers/EnergyBridge-Pref.parquet
```

For a legacy model-facing view, place `seen/` and `unseen/` directly under the source directory with either `history_choices.parquet` or `history_choices.json`. The JSON maps each observed conversation ID to a zero-based choice. Supply exactly one history table. If your authorized scoring file is separate, use `--labels` as described below.

### Conversion commands

Run the command for each dataset you have.

```sh
python -m prt.prepare arena raw/arena data
python -m prt.prepare prism raw/prism data
python -m prt.prepare reddit raw/reddit data
python -m prt.prepare energy raw/energy data
```

## Prepared files

For Arena the directory structure is

```text
data/
  fit/prb/
    arena_fit_histories.jsonl
    arena_fit_targets.jsonl
    arena_fit_labels.jsonl
  evaluation/prb/
    arena_seen_histories.jsonl
    arena_seen_targets.jsonl
    arena_unseen_histories.jsonl
    arena_unseen_targets.jsonl
```

The other datasets replace `arena` with `prism`, `reddit` or `energy`. For a new text corpus, prefer [the JSONL converter](CUSTOM.md). Expert users with a prepared alternative roster in one of the four original schemas can use `--custom` for checking, training and prediction. This bypasses the paper file hashes and counts. The history ownership, source exclusions, chronology and label checks remain active. Nested four-fold fitting requires multiple users with independent sources in each retained fold. The generated example in `python -m tests.tiny --keep scratch` shows a complete small dataset.

One history line, one target line and its separate training label are shown below.

```json
{"key":"h1","person":"p1","session":"s1","context":"Summarize the report","responses":["Short summary","Summary with a reason"],"chosen":1}
```
```json
{"person":"p1","history":["h1"],"target":{"key":"q1","session":"s2","context":"Summarize the update","responses":["One sentence","Two sentences"]}}
```
```json
{"key":"q1","chosen":0}
```

Use 0 for A and 1 for B on disk. The internal Bernoulli target is one for A. Only the loader and prediction writer convert the convention. Reddit uses `post_id` as its source key. EnergyBridge also needs a day `ordinal` and the original schedule text for parsing physical attributes. Do not include an answer inside a target record.

## Separate scoring

`python -m prt.score --run RUN --source RAW` accepts the registered Arena, PRISM, Reddit or EnergyBridge-Pref source directory after verified predictions exist. It checks the published file digests and the registered target ordering, then compares the predictions to the original choices. It does not write the answers to model inputs. Do not supply the raw source directory as the training data directory.

For legacy EnergyBridge inputs with separate authorized answers or for a custom dataset, use `--labels PATH` instead of `--source`. Each external answer line must contain exactly `{"key":"query-id","chosen":1}`. The key is the same as the prediction key. For EnergyBridge it is the evaluation conversation ID. Supply every evaluation key once and no other keys. The model-facing EnergyBridge study release has no evaluation answers. Only a party with authorized answers can complete that scoring step.
