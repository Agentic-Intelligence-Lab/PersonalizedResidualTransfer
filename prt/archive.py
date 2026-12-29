"""Anonymous, inference-only full PRT checkpoints. The backbone is external."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from safetensors.torch import load_file

from . import bank, context, data, model, scopes
from .data import require

SIZES = {
    "0.8B": (1024, 2048, 512),
    "4B": (2560, 4096, 1024),
    "llama-3B": (3072, 3072, 1024),
    "llama-8B": (4096, 4096, 1024),
}
SEEDS = model.SEEDS


def read_state(tensors, meta, size, kind):
    """Validate all tensors against both architecture and serving scope, on CPU."""
    require(meta["model"] == size and meta["dataset"] == kind, "Wrong PRT model or dataset")
    require(meta["format"] == "PRT-R640.1" and meta["arm"] == "ABC", "Wrong PRT method")
    require(tuple(meta["seeds"]) == SEEDS, "Expected seeds 17, 29 and 43, in order")
    h, q, v = SIZES[size]
    target = SimpleNamespace(
        q_proj=SimpleNamespace(
            in_features=h, out_features=q if size.startswith("llama-") else 2 * q
        ),
        v_proj=SimpleNamespace(in_features=h, out_features=v),
        config=SimpleNamespace(model_type="llama" if size.startswith("llama-") else "qwen3_5_text"),
    )
    needed = {"0", "1", "2", "3", "final"}
    if kind in ("prism", "reddit"):
        needed.add("extra5")
    require(set(meta["scopes"]) == needed, "Incomplete serving scopes")
    for j, role in enumerate(("seen", "unseen"), 1):
        spec = meta["split"][role]
        require(
            spec["count"] == data.COUNTS[kind][j] and len(spec["decisions"]) == 3, "Wrong split"
        )
    pool = dict(tensors)

    def get(k, shape=(), *, single=False):
        x = pool.pop(k)
        dtype = torch.float32 if single else torch.float64
        require(
            x.dtype == dtype and tuple(x.shape) == shape and x.isfinite().all().item(),
            "Invalid tensor " + k,
        )
        return x

    def head(key):
        scale = get(key + ".scale").item()
        require(scale > 0, "Invalid readout scale")
        return get(key + ".head", (3, 4), single=True), scale

    def unpack(key):
        def take(name, *shape, single=False):
            return get(key + "." + name, shape, single=single)

        pop = dict(
            alpha=take("pop.alpha", 2),
            theta=take("pop.theta", 1, single=True),
            params=dict(A=take("pop.A", 17), B=(take("pop.B0", 6 * h), take("pop.B1", 10))),
        )
        base = dict(
            pop=pop,
            conflict=take("conflict").item(),
            theta=take("theta", 9, single=True),
            ua=(take("ua0", 17), take("ua1")),
            ud=(take("ud0", 6 * h), take("ud1", 10), take("ud2")),
        )
        teachers, updates = [], []
        for seed in SEEDS:

            def weights(label, layer):
                params = {
                    n: take(f"{seed}.{label}.{n}", *t.shape, single=True)
                    for n, t in layer.state_dict().items()
                }
                layer.load_state_dict(params, strict=True)
                return params

            teacher = weights("teacher", bank.Adapt(target))
            update = weights("joint", context.Update(target))
            scales = take(f"{seed}.scales", 2, single=True)
            require(bool((scales > 0).all()), "Invalid teacher scales")
            teachers.append(
                dict(
                    state=teacher,
                    projection=take(f"{seed}.projection", 64, 16, single=True),
                    scales=scales,
                )
            )
            updates.append(dict(state=update))
        return dict(reference=base, head=head(key), teachers=teachers, updates=updates)

    with torch.random.fork_rng(devices=[]):
        groups = {k: unpack(k) for k in sorted(needed)}
    beta, scale = head("anchor")
    require(not pool, "Unrecognized checkpoint tensors")
    return dict(final=groups["final"]["reference"], head=beta, scale=scale), groups


def open_bundle(root, size, kind):
    root = Path(root)
    path = root / f"{size}-{kind}.safetensors"
    expected = json.loads((root / "index.json").read_text())["sha256"][path.name]
    with path.open("rb") as f:
        actual = hashlib.file_digest(f, "sha256").hexdigest()
    require(actual == expected, "Weight file differs from published manifest")
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = json.loads(f.metadata()["manifest"])
    state, groups = read_state(load_file(path, device="cpu"), meta, size, kind)
    return state, groups, meta, actual


def bind(state, groups, meta, basis, roles, keys):
    """Derive existing split memberships without fitting or storing identifiers."""
    require(basis.blocks == "AB" and basis.kind == meta["dataset"], "Expected an intact A+B basis")
    for role in ("seen", "unseen"):
        require(data.digest(keys[role]) == meta["split"][role]["order"], "Query keys/order changed")
    state = dict(state)
    state["mapping"] = model.outer(basis, roles["fit"])[0]
    state["scopes"] = {}
    seen = set()
    for k, people, keep in scopes.plan(basis, roles, state):
        key = str(k)
        queries = data.episodes_for(people, basis.kind, False, {})
        require(
            data.digest([c.key for c in queries]) == meta["scopes"][key]["order"],
            "Changed cohort order " + key,
        )
        sig = scopes.signature(keep)
        require(sig not in state["scopes"], "Colliding serving cohorts")
        state["scopes"][sig] = groups[key]
        seen.add(key)
    require(seen == set(groups), "Query roster does not match checkpoint")
    return state


def decision_check(scores, meta):
    checks = {}
    for role in ("seen", "unseen"):
        z = scores[role]
        require(
            tuple(z.shape) == (meta["split"][role]["count"], 3) and bool(z.isfinite().all()),
            "Invalid margins",
        )
        digests = [
            hashlib.sha256((v < 0).to(torch.uint8).cpu().numpy().tobytes()).hexdigest() for v in z.T
        ]
        checks[role] = [
            a == b for a, b in zip(digests, meta["split"][role]["decisions"], strict=True)
        ]
    return checks


def main():
    parser = argparse.ArgumentParser(
        description="Load all full PRT states and check layer shapes, no backbone needed"
    )
    parser.add_argument("bundle", type=Path)
    args = parser.parse_args()
    total = 0
    for size in SIZES:
        for kind in data.KINDS:
            _, groups, _, _ = open_bundle(args.bundle, size, kind)
            total += len(groups) * len(SEEDS)
            print(size, kind, "PASS", len(groups), "groups", SEEDS)
    print("Loaded 48 model/dataset/seed cells,", total, "pairs of teacher and joint reader states")


if __name__ == "__main__":
    main()
