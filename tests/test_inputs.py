"""Check source conversions, split boundaries, and label orientation using made-up records."""

import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from prt import data, population, prepare
from prt.model import stable_packet
from prt.public_score import public_answers


def parquet(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), path)


class InputTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def public_test(self, paths, kind, table):
        pins = {}
        roster = {}
        for split in ("seen", "unseen"):
            rows = table[split + "_targets"]
            payload = "".join(
                json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows
            )
            pins[f"{kind}_{split}_targets.jsonl"] = sha256(payload.encode()).hexdigest()
            roster.update({r["target"]["key"]: split for r in rows})
        files = {k: sha256(p.read_bytes()).hexdigest() for k, p in paths.items()}
        with (
            patch.dict(prepare.SOURCES, {kind: dict(parquet=files)}),
            patch.dict(data.PINS, {"files": pins}),
        ):
            answers, _ = public_answers(self.root, kind, roster)
            self.assertEqual(set(answers), set(roster))
            for split in ("seen", "unseen"):
                for row in table[split + "_targets"]:
                    t = row["target"]
                    y = answers[t["key"]]["chosen"]
                    if kind == "reddit":
                        self.assertEqual(y, 9)
                    else:
                        self.assertEqual(t["responses"][y], "preferred")

    def test_author_split(self):
        paths = {}
        for part in ("train", "test", "validation"):
            paths[part] = self.root / f"{part}.parquet"
            rows = [
                dict(
                    user_id=part,
                    conversation_id=f"{part}-{i}",
                    context=[dict(role="user", content=f"request {i}")],
                    chosen={"content": "preferred"},
                    rejected={"content": "other"},
                    split=split,
                )
                for i, split in enumerate(("train", "val", "test"))
            ]
            parquet(paths[part], rows)
        table = prepare.personal_reward_bench(paths, "arena")
        self.public_test(paths, "arena", table)
        for field, records in table.items():
            base = "fit" if field.startswith("fit_") else "evaluation"
            target = self.root / base / "prb" / f"arena_{field}.jsonl"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text("".join(json.dumps(r) + "\n" for r in records))
        raw, menus = data.load(self.root, "arena", registered=False)
        self.assertEqual(set(raw), {"fit"})
        (((_, key, _, menu), hist, y),) = raw["fit"]
        self.assertEqual(menu[1 + 1 - y], "preferred")
        self.assertEqual(len(hist), 1)
        self.assertNotEqual(hist[0][0], key)
        self.assertEqual(len(menus), 2)
        self.assertRaises(ValueError, data.load, self.root, "arena")
        for role in ("seen", "unseen"):
            path = self.root / "evaluation" / "prb" / f"arena_{role}_labels.jsonl"
            path.write_text("Not a readable JSON file")
        raw, _ = data.load(self.root, "arena", prediction=True, registered=False)
        self.assertIsNone(raw["seen"][0][2])
        self.assertIsNone(raw["unseen"][0][2])
        bad = self.root / "evaluation" / "prb" / "arena_seen_targets.jsonl"
        record = json.loads(bad.read_text())
        record["target"]["chosen"] = 1
        bad.write_text(json.dumps(record))
        self.assertRaises(
            ValueError, data.load, self.root, "arena", prediction=True, registered=False
        )

    def test_reddit(self):
        paths = {part: self.root / (part + ".parquet") for part in ("train", "validation")}
        for part in paths:
            rows = []
            for uid in range(40):
                for i in range(50):
                    post = f"example {uid} {i} {part}"
                    rows.append(
                        dict(
                            worker=str(uid),
                            split="train" if part == "train" else "valid2",
                            info={"id": post, "post": post},
                            summaries=[{"text": "A"}, {"text": "B"}],
                            batch="tldr",
                            choice=uid % 2 if part == "train" else 9,
                        )
                    )
            parquet(paths[part], rows)
        table = prepare.reddit(paths)
        self.public_test(paths, "reddit", table)
        self.assertEqual(len(table["fit_labels"]), 400)
        self.assertEqual(len(table["unseen_targets"]), 1000)
        self.assertFalse(any("chosen" in item["target"] for item in table["seen_targets"]))
        self.assertEqual(table["fit_histories"], table["seen_histories"])
        self.assertTrue(all(row["chosen"] in (0, 1) for row in table["unseen_histories"]))

    def test_energy(self):
        observed = {}
        for side, n in [("seen", 120), ("unseen", 80)]:
            history, queries, links = [], [], []
            for i in range(n):
                keys = [f"{side}-{i}-{d}" for d in range(10)]
                person = prepare.digest("EnergyBridge-Personalized|14bd|" + ",".join(keys[:7]))
                for day, k in enumerate(keys):
                    row = dict(
                        user_id=person,
                        conversation_id=k,
                        context=[{"content": k}],
                        response_a={"content": "A"},
                        response_b={"content": "B"},
                    )
                    if day < 7:
                        observed[k] = day % 2
                        history.append(row)
                    else:
                        queries.append(row)
                        links.append(dict(conversation_id=k, history_ids=keys[:7]))
            for name, rows in (
                ("history_text", history),
                ("test", queries),
                ("history_map", links),
            ):
                parquet(self.root / side / (name + ".parquet"), rows)
        (self.root / "history_choices.json").write_text(json.dumps(observed))
        table = prepare.energy(self.root)
        self.assertEqual(len(table["fit_labels"]), 360)
        self.assertEqual(len(table["unseen_targets"]), 240)
        self.assertEqual({x["ordinal"] for x in table["fit_histories"]}, {1, 2, 3, 4})
        self.assertEqual({r["target"]["ordinal"] for r in table["fit_targets"]}, {5, 6, 7})
        self.assertEqual({r["target"]["ordinal"] for r in table["seen_targets"]}, {8, 9, 10})
        self.assertTrue(all(len(r["history"]) == 7 for r in table["unseen_targets"]))

        # The distribution separates legal history votes from all ten days.
        release = self.root / "data/EnergyBridge-Pref"
        for side in ("seen", "unseen"):
            release.mkdir(parents=True, exist_ok=True)
            (self.root / side).rename(release / side)
        entries = [dict(conversation_id=k, chosen=v) for k, v in observed.items()]
        past = release / "history_choices.parquet"
        parquet(past, entries)
        self.assertEqual(prepare.energy(self.root), table)
        answers = []
        roster = {}
        for split in ("seen", "unseen"):
            items = table[split + "_histories"] + [
                row["target"] for row in table[split + "_targets"]
            ]
            for item in items:
                if "chosen" not in item:
                    roster[item["key"]] = split
                answers.append(
                    dict(
                        conversation_id=item["key"],
                        user_id=item["person"],
                        day=item["ordinal"],
                        chosen=item.get("chosen", 1),
                    )
                )
        name = "answers/EnergyBridge-Pref.parquet"
        path = self.root / name
        parquet(path, answers)
        pins = {name: sha256(path.read_bytes()).hexdigest()}
        with patch.dict(prepare.SOURCES, {"energy": {"sha256": pins}}):
            actual, digest = public_answers(self.root, "energy", roster)
            self.assertEqual((len(actual), digest), (600, pins[name]))
            self.assertTrue(all(r["chosen"] == 1 for r in actual.values()))
            answers[0]["chosen"] ^= 1
            parquet(path, answers)
            pins[name] = sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "Historical choice mismatch"):
                public_answers(self.root, "energy", roster)
        parquet(past, entries + entries[:1])
        with self.assertRaisesRegex(ValueError, "Duplicate historical"):
            prepare.energy(self.root)

    def test_alias_closure(self):
        history = (("h1", "a", 0, 1, 1), ("h2", "b", 1, 0, 2))
        row = population.Example("p", history, (("q", "c", 2, None),))
        other = population.Example("u", (), (("r", "c", 1, None),))
        aliases = data.connected(
            {"seen": [row, other]}, SimpleNamespace(kind="arena", origins=[b"a", b"b", b"a"])
        )
        tagged = data.canonical_people([row], aliases)
        self.assertFalse(data.episodes_for(tagged, "arena", False, {})[0].h)

    def test_empty_history(self):
        case = data.Case("p", "k", "s", (), 1, None, 1.0, False)
        view = (torch.tensor([0.0, 1.0]), [torch.ones(2, 1)], torch.ones(1))
        packet, _, src, _ = stable_packet(
            [case], SimpleNamespace(device="cpu"), {"final": view}, None
        )
        self.assertEqual(src.tolist(), [[-1]])
        self.assertFalse(packet["rho"].any())
        self.assertEqual(packet["b"].tolist(), [[0.0, 1.0]])
