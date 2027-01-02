# Running on a new dataset

Use this path for pairs of text candidates with a known support history per user. Supply the split and permissible history up front. This adapter never samples other users, guesses the preferred answer from a string, or looks up a target label in a test file.

## 1. Inspect a complete example

```sh
python -m tests.portable --example-only --keep demo
python -m prt.convert demo/episodes.jsonl demo/input
python -m prt.check --data demo/input --dataset custom
```

The fixture has 20 training users and four unseen users, with zero, one or several support records at test time. It is only a format and execution example.

## 2. Map a new source to JSONL

One UTF-8 line represents one target. Both responses and the context are literal text. Here is a single training episode.

```json
{"split":"fit","person":"p7","key":"q3","source":"post3","context":"Summarize the return terms.","responses":["Full refund within 30 days.","Returns are allowed."],"chosen":0,"history":[{"key":"h1","source":"post1","context":"Summarize the shipping rule.","responses":["Ships tomorrow.","Ships tomorrow for members."],"chosen":1},{"key":"h2","source":"post2","context":"Summarize the warranty.","responses":["Covers parts for one year.","Parts are covered."],"chosen":0}]}
```

The separate evaluation record has no target choice.

```json
{"split":"unseen","person":"p8","key":"q8","source":"post8","context":"Summarize the refund rule.","responses":["Refunds take one week.","Refunds are available."],"history":[{"key":"h7","source":"post7","context":"Summarize the renewal terms.","responses":["Annual renewal.","Renews each year unless cancelled."],"chosen":1}]}
```

The external answer file contains just the target key and a zero-based choice. It is read only by the scorer.

```json
{"key":"q8","chosen":0}
```

- `chosen=0` selects the first response. `chosen=1` selects the second. Keep both the values and display order consistent. Randomize candidate order independently of preference before conversion if the upstream data always put winners first. Apply the same permutation to the external answers.
- `person` is a stable opaque user ID. `key` identifies a judgment. `source` identifies a whole independent conversation, post or decision event. Several comparisons can share a source. Use globally consistent IDs for repeated prompts. The converter rejects identical normalized contexts under different source IDs.
- `fit` supplies real training targets and labeled histories. `seen` supplies queries for a training user. `unseen` users must be absent from fitting. At least one evaluation role is required. A file may contain only fit and unseen rows.
- Within each training user, reuse the same history across questions or use disjoint panels. Reusing one history event under different users, putting a target in any history, making a history item share its target source, or inserting evaluation choices in the inputs causes an error.
- Histories must already be available at prediction time. Generic sessions are treated as exchangeable within a panel. Do not use this interface for a strictly temporal study unless this assumption is valid. The separate EnergyBridge path enforces day order and parses schedule attributes.
- Choose a sufficient number of independent owners and sources. The four-fold fits are nested. A few sample records do not suffice. The full contextual path needs examples with at least two distinct historical sources and nonzero validation signal. `prt.check` examines roster overlap and surviving users before loading a model. Gradient checks occur during fitting.
- A repeated target stored under a new ID, a paraphrase of a held prompt, a user ID that fragments one real person, or access to future actions can cause leakage. Supply reliable IDs and audit the source split. The converter cannot recover this information from text alone.

## 3. Train, reload and score

Replace `mine/episodes.jsonl` and `private/mine.jsonl` with your two files. There are no code or registry edits.

```sh
set -eu
python -m prt.convert mine/episodes.jsonl mine/input
python -m prt.check --dataset custom --data mine/input
set -- --data mine/input --dataset custom --size 0.8B --model models/Qwen3.5-0.8B \
  --output runs/mine
python -m prt train "$@" --plan-queries
python -m prt predict "$@"
python -m prt.score --run runs/mine --labels private/mine.jsonl --output runs/mine/score.json
```

The converter first validates staged files, then installs them under the new output directory. The text model, optimization, source validation and scoring rules stay unchanged. New datasets have no archived benchmark reference.
