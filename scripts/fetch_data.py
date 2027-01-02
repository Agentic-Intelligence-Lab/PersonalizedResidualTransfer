"""Stage only the pinned input files. Run through scripts/prepare_data.sh."""

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / "prt/sources.json").read_text())


def verify(path, expected):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Check the dataset revision.")
    print(f"Verified {path.name}")


def text_files(dataset, spec, dest):
    for split, expected in spec["parquet"].items():
        target = dest / f"{split}.parquet"
        if not target.exists():
            from huggingface_hub import hf_hub_download

            name = (
                f"comparisons/{split}/0000.parquet"
                if dataset == "reddit"
                else f"data/{split}-00000-of-00001.parquet"
            )
            source = hf_hub_download(
                spec["repository"].split("/datasets/")[1],
                name,
                repo_type="dataset",
                revision=spec["revision"],
            )
            verify(Path(source), expected)
            target.parent.mkdir(parents=True, exist_ok=True)
            with open(source, "rb") as src, target.open("xb") as out:
                shutil.copyfileobj(src, out)
        verify(target, expected)


def energy_files(archive, expected, dest):
    missing = []
    for name, digest in expected.items():
        if (dest / name).exists():
            verify(dest / name, digest)
        else:
            missing.append(name)
    if not missing:
        return
    if not archive.is_file():
        raise FileNotFoundError(
            f"Missing {archive}. Set ENERGY_ZIP to the EnergyBridge-Pref benchmark ZIP."
        )

    # Use only manifest paths. The archive may have an arbitrary top-level directory.
    verified = {}
    with ZipFile(archive) as z:
        for name in missing:
            matches = [
                f for f in z.infolist() if f.filename == name or f.filename.endswith("/" + name)
            ]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one copy of {name} in the ZIP")
            payload = z.read(matches[0])
            if hashlib.sha256(payload).hexdigest() != expected[name]:
                raise ValueError(f"Unexpected EnergyBridge-Pref file: {name}")
            verified[name] = payload
    for name, payload in verified.items():
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(payload)
        verify(path, expected[name])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=tuple(SOURCES))
    dataset = parser.parse_args().dataset
    spec = SOURCES[dataset]
    dest = ROOT / "raw" / dataset
    if dataset == "energy":
        archive = Path(os.environ.get("ENERGY_ZIP", ROOT.parent / "EnergyBridge-Pref.zip"))
        energy_files(archive, spec["sha256"], dest)
    else:
        text_files(dataset, spec, dest)


if __name__ == "__main__":
    main()
