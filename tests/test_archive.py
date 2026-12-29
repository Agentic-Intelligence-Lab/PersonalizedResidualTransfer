"""Check the optional checkpoint route without distributing real parameters or queries."""

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import torch

from prt import archive, run


class CheckpointTest(unittest.TestCase):
    def test_signed_boundary_and_seed_order(self):
        self.assertEqual(tuple(archive.SEEDS), (17, 29, 43))
        z = torch.tensor([[0.0, -1.0, -2.0], [-1.0, 2.0, -1.0]])
        sig = [hashlib.sha256(bytes(b)).hexdigest() for b in ([0, 1], [1, 0], [1, 1])]
        meta = {"split": {r: {"count": 2, "decisions": sig} for r in ("seen", "unseen")}}
        result = archive.decision_check({"seen": z, "unseen": z[:, [1, 0, 2]]}, meta)
        self.assertEqual(result, dict(seen=[True] * 3, unseen=[False, False, True]))

    def test_no_foreign_or_unplanned_data(self):
        with self.assertRaisesRegex(ValueError, "Wrong PRT model"):
            archive.read_state({}, dict(model="4B", dataset="prism"), "0.8B", "prism")
        bad = SimpleNamespace(
            command="predict",
            arm="ABC",
            dataset="custom",
            custom=True,
            bundle=Path("irrelevant"),
            plan_queries=False,
            method="r640",
        )
        with self.assertRaisesRegex(ValueError, "only for registered"):
            run.execute(bad)

    def test_damaged_checkpoint_refused(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            f = root / "4B-reddit.safetensors"
            f.write_bytes(b"damaged")
            (root / "index.json").write_text(json.dumps({"sha256": {f.name: "0" * 64}}))
            with self.assertRaisesRegex(ValueError, "Weight file differs"):
                archive.open_bundle(root, "4B", "reddit")

    def test_prediction_receipt(self):
        with TemporaryDirectory() as folder:
            root = Path(folder) / "ABC"
            root.mkdir()
            keys = {"seen": ["seen-key"], "unseen": ["unseen-key"]}
            values = {
                "seen": torch.tensor([[0.0, -1.0, 1.0]]),
                "unseen": torch.tensor([[0.1, 1.0, 1.0]]),
            }
            with patch("builtins.print"):
                run.save_predictions(root, {}, dict(weights="test"), values, keys, "ABC")
            self.assertEqual(
                json.loads((root / "predictions.json").read_text())["seeds"], [17, 29, 43]
            )
            records = [json.loads(s) for s in (root / "predictions.jsonl").read_text().splitlines()]
            self.assertEqual(records[0]["chosen"], [0, 1, 0])
            self.assertEqual(records[1]["chosen"], [0, 0, 0])
