"""Train on fit files only. Predict in a separate pass using the new weights."""

import hashlib
import json
from pathlib import Path

import torch
import transformers

from . import data, model, population
from .data import require


def file_hash(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(raw, menus, bank, native, kind, arm):
    rows = {role: population.episodes(samples, menus, kind) for role, samples in raw.items()}
    keys = {role: [x[0][1] for x in samples] for role, samples in raw.items()}
    basis = population.Basis(bank, menus, kind, arm.replace("C", ""), rows["fit"])
    basis.device = native.body.embed_tokens.weight.device
    aliases = data.connected(rows, basis)
    roles = {role: data.canonical_people(group, aliases) for role, group in rows.items()}
    reader = None
    if "C" in arm:
        from .encoder import make_reader

        reader = make_reader(native, bank, basis)
    return basis, roles, keys, reader


def version():
    files = sorted(f for f in Path(__file__).parent.iterdir() if f.suffix in (".py", ".json"))
    return dict(
        code=data.digest([(f.name, file_hash(f)) for f in files]),
        torch=str(torch.__version__),
        transformers=transformers.__version__,
    )


def fit_signature(raw, kind, size, arm):
    return dict(
        revision=version(),
        dataset=kind,
        backbone=size,
        arm=arm,
        seeds=list(model.SEEDS),
        fit=data.digest(raw["fit"]),
    )


def train(output, raw, menus, bank, native, kind, size, arm, method, token_bank, features=None):
    from . import scopes

    directory = output / arm
    directory.mkdir(parents=True, exist_ok=False)
    basis, roles, _, reader = prepare(raw, menus, bank, native, kind, arm)
    print(f"Training {arm} from scratch on {len(raw['fit'])} targets", flush=True)
    state = model.fit(basis, roles["fit"], reader, arm)
    state = scopes.fit(token_bank, basis, roles, reader, state)
    filename = directory / "weights.pt"
    with filename.open("xb") as f:
        torch.save(state, f)
    info = fit_signature(raw, kind, size, arm)
    if "scopes" in state:
        info["context_audit"] = [
            {
                "teacher": [teacher["audit"] for teacher in scope["teachers"]],
                "joint": [update["audit"] for update in scope["updates"]],
            }
            for scope in state["scopes"].values()
        ]
    info.update(
        weights=file_hash(filename),
        features=len(menus),
        feature_receipt=features,
        method=method,
        planned=data.digest(raw) if "seen" in raw else None,
    )
    (directory / "fit.json").write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    return info


def predict(output, raw, menus, bank, native, kind, size, arm, method, token_bank, features=None):
    from . import scopes

    directory = output / arm
    filename = directory / "weights.pt"
    info = json.loads((directory / "fit.json").read_text())
    expected = fit_signature(raw, kind, size, arm)
    require(info.get("feature_receipt") == features, "Feature cache changed after training")
    require(
        info["planned"] is None or info["planned"] == data.digest(raw),
        "Query plan changed after fitting",
    )
    require(info["method"] == method, "Training and prediction method mismatch")
    require(all(info[k] == v for k, v in expected.items()), "Training inputs or method differ")
    require(file_hash(filename) == info["weights"], "Checkpoint differs from training receipt")
    state = torch.load(filename, map_location="cpu", weights_only=True)
    basis, roles, keys, reader = prepare(raw, menus, bank, native, kind, arm)
    scores = scopes.predict(token_bank, basis, roles, keys, reader, state)
    return save_predictions(directory, raw, info, scores, keys, arm)


def save_predictions(directory, raw, info, scores, keys, arm):
    records = []
    for role, margins in scores.items():
        for key, values in zip(keys[role], margins.tolist(), strict=True):
            records.append(
                dict(key=key, split=role, margin=values, chosen=[int(x < 0) for x in values])
            )
    path = directory / "predictions.jsonl"
    with path.open("x") as f:
        for row in records:
            f.write(json.dumps(row, allow_nan=False) + "\n")
    manifest = dict(
        checkpoint=info["weights"],
        data=data.digest(raw),
        predictions=file_hash(path),
        n=len(records),
        seeds=list(model.SEEDS),
    )
    (directory / "predictions.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{arm}: {len(records)} blind predictions")
    return scores


def execute(args, backbone=None):
    if not __debug__:
        raise RuntimeError("Enable Python assertions for source-exclusion checks")
    from .encoder import extract, load_backbone

    training = args.command == "train"
    bundle = getattr(args, "bundle", None)
    if bundle is not None:
        from . import archive

        require(
            not training
            and not args.custom
            and args.arm == "ABC"
            and args.method == "r640"
            and not args.plan_queries,
            "The anonymous PRT bundle is only for registered full R640 prediction",
        )
        saved = archive.open_bundle(bundle, args.size, args.dataset)
    require(args.arm == "ABC" and args.method == "r640", "Expected the complete R640 method")
    arm = "ABC"
    directory = args.output / arm
    if training or bundle is not None:
        require(
            not directory.exists(),
            f"Choose a new output directory. Already exists: {directory}",
        )
    else:
        require(
            (directory / "fit.json").is_file() and not (directory / "predictions.jsonl").exists(),
            f"Need a fitted model without predictions: {directory}",
        )
    raw, menus = data.load(
        args.data,
        args.dataset,
        prediction=not training or getattr(args, "plan_queries", False),
        registered=not args.custom,
    )
    owners = {packet[0][0] for packet in raw["fit"]}
    require(
        len(owners) >= 4,
        "Four-fold estimation requires at least four training users. Nested fits need more.",
    )
    require(
        any(len({h[1] for h in hist}) > 1 for _, hist, _ in raw["fit"]),
        "Contextual training needs examples with at least two distinct historical sources",
    )
    if backbone is not None:
        require(
            args.size in ("tiny-0.8B", "tiny-4B", "tiny-llama-3B", "tiny-llama-8B") and args.custom,
            "Test backbone used in a paper run",
        )
    if backbone is None:
        require(args.size in ("0.8B", "4B", "llama-3B", "llama-8B"), "Unknown backbone")
        require(
            torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
            "A BF16 CUDA device is required",
        )
        backbone = load_backbone(args.model, args.size, "cuda")
    native, tokenizer, head = backbone
    folder = getattr(args, "features", None)
    features = None
    if folder is None:
        print(f"Extracting features for {len(menus)} comparisons", flush=True)
        bank = extract(native, tokenizer, head, list(menus), args.size.endswith("0.8B"))
    else:
        from .freeze import read

        require(
            not training or args.plan_queries, "Cached inputs require --plan-queries at fit time"
        )
        bank, features = read(folder, args.dataset, args.size, menus)
    method = args.method
    from . import scopes

    basis, roles, _, _ = prepare(raw, menus, bank, native, args.dataset, "AB")
    offload = getattr(args, "offload_kv", None)
    if offload is None:
        offload = args.size == "llama-8B" and args.dataset == "prism"
    print(
        "Frozen K/V storage:",
        "host" if offload else native.body.embed_tokens.weight.device,
        flush=True,
    )
    token_bank = scopes.make_bank(native, tokenizer, menus, roles, basis, offload=offload)
    del basis, roles
    if bundle is not None:
        state, groups, meta, sha = saved
        basis, roles, keys, reader = prepare(raw, menus, bank, native, args.dataset, "ABC")
        state = archive.bind(state, groups, meta, basis, roles, keys)
        scores = scopes.predict(token_bank, basis, roles, keys, reader, state)
        checks = archive.decision_check(scores, meta)
        info = fit_signature(raw, args.dataset, args.size, "ABC")
        info.update(
            weights=sha,
            method=method,
            planned=data.digest(raw),
            origin="archive",
            feature_receipt=features,
            features=len(menus),
        )
        directory = args.output / "ABC"
        directory.mkdir(parents=True, exist_ok=False)
        (directory / "fit.json").write_text(json.dumps(info, indent=2) + "\n")
        save_predictions(directory, raw, info, scores, keys, "ABC")
        (directory / "agreement.json").write_text(json.dumps(checks, indent=2) + "\n")
        require(
            all(all(row) for row in checks.values()),
            "Hard decisions differ from the original run. Inspect agreement.json and your numerical environment.",
        )
        print("PASS both splits, all three seed-specific decision vectors")
        return
    operation = train if training else predict
    operation(
        args.output,
        raw,
        menus,
        bank,
        native,
        args.dataset,
        args.size,
        arm,
        method,
        token_bank,
        features,
    )
