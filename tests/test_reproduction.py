import json
import unittest
from hashlib import sha256
from pathlib import Path

from check_reproduction import check
from prt.data import COUNTS


class DecisionTest(unittest.TestCase):
    def test_digest_inventory(self):
        root = Path(__file__).resolve().parents[1]
        reference = json.loads((root / "decision_digests.json").read_text())
        self.assertEqual(
            set(reference),
            {f"{s}-{d}" for s in ("0.8B", "4B", "llama-3B", "llama-8B") for d in COUNTS},
        )
        for entry in reference.values():
            self.assertEqual(set(entry), {"seen", "unseen"})
            for values in entry.values():
                self.assertEqual(len(values), 3)
                self.assertTrue(all(len(bytes.fromhex(x)) == 32 for x in values))

    def test_one_decision(self):
        info = dict(method="r640", backbone="4B", dataset="arena")
        reference, rows = {}, {}
        for split, n in zip(("seen", "unseen"), COUNTS["arena"][1:], strict=True):
            rows.update({(split, j): dict(split=split, chosen=[0, 0, 0]) for j in range(n)})
            reference[split] = [sha256(bytes(n)).hexdigest()] * 3
        corpus = {"4B-arena": reference}
        self.assertTrue(all(all(s.values()) for s in check(rows, info, corpus).values()))
        rows[("unseen", 12)]["chosen"][1] = 1
        result = check(rows, info, corpus)
        self.assertEqual(result["unseen"], {"17": True, "29": False, "43": True})
        self.assertTrue(all(result["seen"].values()))
        del rows[("unseen", 12)]
        with self.assertRaisesRegex(ValueError, "Wrong count"):
            check(rows, info, corpus)
