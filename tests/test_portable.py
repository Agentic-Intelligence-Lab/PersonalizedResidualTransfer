"""Custom imports, target separation and paired evaluation."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from prt import data
from prt.convert import convert
from prt.score import keyed, summarize

from .portable import sample


class PortableTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def build(self, items):
        path = self.root / "inputs.jsonl"
        path.write_text("".join(json.dumps(r) + "\n" for r in items))
        return convert(path, self.root / "data")

    def test_unseen_only(self):
        train, _ = sample(0, "fit")
        pred, _ = sample(2, "unseen")
        self.build([train, pred])
        roles, _ = data.load(self.root / "data", "custom", registered=False, prediction=True)
        self.assertFalse(roles["seen"])
        self.assertEqual(roles["fit"][0][2], 1 - train["chosen"])
        self.assertIsNone(roles["unseen"][0][2])
        self.assertEqual(len(roles["unseen"][0][1]), 4)

    def test_invalid(self):
        for fault in [
            "eval",
            "self",
            "renamed",
            "other",
            "owner",
            "unknown",
            "history",
            "notbinary",
        ]:
            train, _ = sample(0, "fit")
            pred, _ = sample(2, "unseen")
            h = pred["history"][0]
            if fault == "eval":
                pred["chosen"] = 1
            if fault == "self":
                h["source"] = pred["source"]
            if fault == "renamed":
                h.update(
                    source=pred["source"],
                    context=pred["context"],
                    responses=pred["responses"][::-1],
                )
            if fault == "other":
                pred["history"][0] = train["history"][0]
            if fault == "owner":
                pred["person"] = train["person"]
            if fault == "unknown":
                pred["split"] = "seen"
            if fault == "history":
                h["key"] = train["key"]
            if fault == "notbinary":
                h["chosen"] = True
            with self.subTest(case=fault):
                with self.assertRaises(ValueError):
                    self.build([train, pred])
                self.assertFalse((self.root / "data").exists())

    def test_seed_accuracy(self):
        records = {"x": {"chosen": [0, 1, 1]}, "y": {"chosen": [1, 0, 1]}}
        r = summarize({"ABC": records}, {"x": 0, "y": 0}, ["x", "y"])
        result = r["arms"]["ABC"]
        self.assertEqual(result["correct"], [1, 1, 0])
        self.assertEqual(result["accuracy_pct"], [50.0, 50.0, 0.0])
        self.assertAlmostEqual(result["mean_pct"], 100 / 3)
        path = self.root / "truth.jsonl"
        path.write_text('{"key":"x","chosen":0}\n' * 2)
        self.assertRaises(ValueError, keyed, path)
