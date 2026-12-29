"""Check the source manifest and run offline fixtures without any user data or weights."""

import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def manifest():
    seen = set()
    for record in (ROOT / "SHA256SUMS").read_text().splitlines():
        digest, name = record.split("  ", 1)
        path = ROOT / name
        if name in seen or not path.resolve().is_relative_to(ROOT) or path.is_symlink():
            raise ValueError(f"Unexpected path: {name}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
        seen.add(name)
    required = {
        str(p.relative_to(ROOT))
        for p in ROOT.rglob("*.py")
        if len(p.relative_to(ROOT).parts) == 1 or p.relative_to(ROOT).parts[0] in {"prt", "tests"}
    }
    if not seen or not required <= seen:
        raise ValueError("Missing or extra Python source")
    print(f"PASS {len(seen)} source manifest entries", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extended", action="store_true", help="Test all tiny backbone profiles")
    parser.add_argument("--manifest-only", action="store_true", help="Standard library only")
    args = parser.parse_args()
    manifest()
    if args.manifest_only:
        return
    env = os.environ.copy()
    for key in ("PYTHONPATH", "PYTHONHOME", "PYTHONOPTIMIZE"):
        env.pop(key, None)
    env.update(
        HF_HUB_OFFLINE="1",
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        TOKENIZERS_PARALLELISM="false",
        PYTHONHASHSEED="0",
    )
    commands = ["unittest discover -v", "tests.portable"]
    if args.extended:
        commands.extend(
            [
                "tests.stages",
                "tests.tiny --depth 24",
                "tests.tiny --depth 32",
                "tests.tiny --llama --depth 28",
                "tests.tiny --llama --depth 32",
                "tests.kv",
            ]
        )
    for command in commands:
        print("Running", command, flush=True)
        subprocess.run(
            [sys.executable, "-B", "-m", *command.split()], cwd=ROOT, env=env, check=True
        )
    print("PASS offline fixtures")


if __name__ == "__main__":
    main()
