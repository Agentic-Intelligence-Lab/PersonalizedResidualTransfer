"""Select TL;DR workers and pairs using the fixed sampling seed."""

import collections
import hashlib
import unicodedata

import pyarrow.parquet as pq


def h(x):
    return hashlib.sha256(str(x).encode()).hexdigest()


def norm(x):
    return " ".join(unicodedata.normalize("NFKC", x or "").casefold().split())


def reddit(paths):
    def rank(tag, x):
        return h(f"42|{tag}|{x}")

    pools = [collections.defaultdict(dict) for _ in range(2)]
    blocked = set()
    dropped = collections.Counter()
    for is_test in [0, 1]:
        for part in ["validation"] if is_test else ["train", "validation"]:
            table = pq.read_table(
                paths[part],
                columns=["worker", "split", "info", "summaries", "batch"],
                use_threads=False,
            )
            for idx, r in enumerate(table.to_pylist()):
                if (r["split"] == "valid2") != bool(is_test) or "cnndm" in r["batch"].lower():
                    continue
                info = r["info"] or {}
                post = info.get("post") or ""
                pid = info.get("id")
                w = r["worker"]
                sid = h(norm(post))
                if not is_test:
                    blocked.update([pid, sid])
                if not pid or not w or not norm(post):
                    dropped["missing"] += 1
                    continue
                if is_test and (pid in blocked or sid in blocked):
                    dropped["cross"] += 1
                    continue
                responses = [v["text"] for v in r["summaries"]]
                if (
                    len(responses) != 2
                    or any(not norm(x) for x in responses)
                    or norm(responses[0]) == norm(responses[1])
                ):
                    dropped["invalid_pair"] += 1
                    continue
                u = h("reviewer:" + w)
                key = f"reddit-{part}-{idx}"
                record = dict(
                    key=key,
                    session=sid,
                    person=u,
                    post_id=pid,
                    origin=r["split"],
                    row=idx,
                    part=part,
                    context="Summarize the following Reddit post.\n\n" + post,
                    responses=responses,
                    candidate_ids=[h(x) for x in responses],
                )
                pool = pools[is_test][u]
                if sid not in pool or rank("pair", key) < rank("pair", pool[sid]["key"]):
                    pool[sid] = record
            del table
    early_pool, query_pool = pools
    eligible = [
        u for u in sorted(query_pool) if len(early_pool[u]) >= 20 and len(query_pool[u]) >= 50
    ]
    candidates = [u for u in eligible if len(early_pool[u]) >= 40]

    assert len(eligible) >= 40 and len(candidates) >= 20
    seen = sorted(candidates, key=lambda u: rank("seen", u))[:20]
    unseen = sorted(set(eligible) - set(seen), key=lambda u: rank("unseen", u))[:20]
    assert not set(seen) & set(unseen) and len(unseen) == 20
    chosen = {}
    for part in paths:
        split = pq.read_table(paths[part], columns=["split"], use_threads=False)[
            "split"
        ].to_pylist()
        ix = [i for i, v in enumerate(split) if v != "valid2"]
        observed = pq.read_table(
            paths[part], columns=["choice"], filters=[("split", "!=", "valid2")], use_threads=False
        )
        chosen[part] = dict(zip(ix, observed["choice"].to_pylist(), strict=True))

    def old(r):
        assert r["origin"] in ["train", "valid1"]
        y = chosen[r["part"]][r["row"]]
        assert y in (0, 1)
        return {**r, "chosen": y}

    support = {}
    qs = {}
    fit = {}
    shared = []

    def pick(pool, n, tag):
        records = sorted(pool.values(), key=lambda x: rank(tag, x["key"]))[:n]
        assert len({r["post_id"] for r in records}) == n == len({r["session"] for r in records})
        return records

    for u in seen + unseen:
        early = [old(r) for r in pick(early_pool[u], 40 if u in seen else 20, "early")]
        support[u] = early[:20]
        if u in seen:
            fit[u] = early[20:]
            shared.extend(early)
        qs[u] = pick(query_pool[u], 50, "query")
        assert all(r["origin"] == "valid2" and "chosen" not in r for r in qs[u])
    assert len(shared) == 800 and set(u["person"] for u in shared) == set(seen)
    assert not {r["session"] for u in qs for r in qs[u]} & {
        r["session"] for u in support for r in support[u] + fit.get(u, [])
    }

    table = {}
    for role, people, questions in [("fit", seen, fit), ("seen", seen, qs), ("unseen", unseen, qs)]:
        targets, labels = [], []
        for user in people:
            for candidate in questions[user]:
                target = candidate.copy()
                if role == "fit":
                    labels.append(dict(key=target["key"], chosen=target.pop("chosen")))
                assert "chosen" not in target
                targets.append(
                    dict(person=user, target=target, history=[r["key"] for r in support[user]])
                )
        table[role + "_histories"] = [r for user in people for r in support[user]]
        table[role + "_targets"] = targets
        if role == "fit":
            table[role + "_labels"] = labels
    return table
