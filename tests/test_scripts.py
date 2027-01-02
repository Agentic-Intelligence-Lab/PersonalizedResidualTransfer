"""Offline contracts for the documented dataset commands."""

import hashlib
import os
import shlex
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from scripts.fetch_data import energy_files, text_files

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "0.8B": "Qwen3.5-0.8B",
    "4B": "Qwen3.5-4B",
    "llama-3B": "Llama-3.2-3B-Instruct",
    "llama-8B": "Llama-3.1-8B-Instruct",
}


class ScriptTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.env = dict(os.environ, PRT_MODELS="my models", PRT_RUNS="new runs")

    def command(self, dataset, *args):
        return subprocess.run(
            ["bash", ROOT / "scripts" / f"run_{dataset}.sh", *args],
            cwd=self.root, text=True, capture_output=True, env=self.env,
        )

    def test_commands(self):
        for dataset in ("arena", "prism", "reddit", "energy"):
            for size, name in MODELS.items():
                with self.subTest(dataset=dataset, size=size):
                    result = self.command(dataset, size, "--dry-run")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    output = f"new runs/{size}/{dataset}"
                    common = ["--dataset", dataset, "--data", "data"]
                    args = common + ["--size", size, "--model", f"my models/{name}",
                                     "--output", output]
                    self.assertEqual([shlex.split(line) for line in result.stdout.splitlines()], [
                        ["python", "-m", "prt.check", *common],
                        ["python", "-m", "prt", "train", *args, "--plan-queries"],
                        ["python", "-m", "prt", "predict", *args],
                        ["python", "-m", "prt.score", "--run", output, "--source",
                         f"raw/{dataset}", "--output", f"{output}/score.json"],
                    ])
        self.assertEqual(self.command("arena", "bad-size", "--dry-run").returncode, 2)
        self.assertEqual(self.command("arena", "--dry-run", "--custom").returncode, 2)

    def test_pinned_downloads(self):
        fixture = self.root / "sample"
        fixture.write_bytes(b"fixture")
        digest = hashlib.sha256(b"fixture").hexdigest()
        for kind in ("arena", "prism", "reddit"):
            dest = self.root / kind
            source = dict(repository="https://huggingface.co/datasets/example/test",
                          revision="fixture", parquet={"train": digest})
            path = ("comparisons/train/0000.parquet" if kind == "reddit"
                    else "data/train-00000-of-00001.parquet")
            with patch("huggingface_hub.hf_hub_download", return_value=fixture) as download:
                text_files(kind, source, dest)
                text_files(kind, source, dest)
                download.assert_called_once_with(
                    "example/test", path, repo_type="dataset", revision="fixture"
                )
                (dest / "train.parquet").write_bytes(b"modified")
                with self.assertRaises(ValueError):
                    text_files(kind, source, dest)

    def test_benchmark_zip(self):
        dest = self.root / "raw"
        archive = self.root / "benchmark.zip"
        expected = {"data/choices.parquet": hashlib.sha256(b"choices").hexdigest()}
        with ZipFile(archive, "w") as z:
            z.writestr("folder/data/choices.parquet", b"choices")
            z.writestr("other.parquet", b"unused")
        energy_files(archive, expected, dest)
        self.assertEqual((dest / "data/choices.parquet").read_bytes(), b"choices")
        self.assertFalse((dest / "other.parquet").exists())
        with ZipFile(archive, "a") as z:
            z.writestr("copy/data/choices.parquet", b"other")
        with self.assertRaises(ValueError):
            energy_files(archive, expected, self.root / "fresh")
