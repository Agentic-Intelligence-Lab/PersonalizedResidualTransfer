"""Install one pinned Linux environment for all four pretrained backbones."""

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

from preflight import ROOT, locked_versions
from verify import manifest


def stages(lock):
    pins = locked_versions(lock)
    lines = [
        s.strip() for s in lock.read_text().splitlines() if s.strip() and not s.startswith("#")
    ]
    native = [s for s in lines if s.startswith("causal-conv1d @ ")]
    wheels = [s for s in lines if s not in native]
    if len(native) != 1 or len(wheels) + 1 != len(pins):
        raise ValueError("Expected a single pinned CUDA extension source")
    return pins, wheels, native[0]


def build_env():
    py = (ROOT / ".python-version").read_text().strip()
    if platform.python_implementation() != "CPython" or platform.python_version() != py:
        raise SystemExit(f"Use CPython {py} to create the virtual environment.")
    if sys.platform != "linux" or platform.machine() != "x86_64" or sys.prefix == sys.base_prefix:
        raise SystemExit("Use a clean Python venv on Linux x86_64.")
    home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = str(Path(home) / "bin/nvcc") if home else shutil.which("nvcc")
    if not nvcc or not Path(nvcc).is_file() or not shutil.which("c++"):
        raise SystemExit("Install a C++ compiler and CUDA Toolkit 12.8. Check CUDA_HOME and PATH.")
    info = subprocess.check_output([nvcc, "--version"], text=True)
    if not re.search(r"release 12[.]8\b", info):
        raise SystemExit("Use the CUDA 12.8 compiler matching the locked PyTorch wheel.")
    env = os.environ.copy()
    env["CUDA_HOME"] = str(Path(nvcc).resolve().parents[1])
    env["CAUSAL_CONV1D_FORCE_BUILD"] = "TRUE"
    env["CAUSAL_CONV1D_SKIP_CUDA_BUILD"] = "FALSE"
    env.setdefault("MAX_JOBS", "2")
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="Inspect the lock without installing")
    args = parser.parse_args()
    manifest()
    pins, wheels, source = stages(ROOT / "requirements.txt")
    print(f"Step 1: {len(wheels)} wheels including torch {pins['torch']}", flush=True)
    print(f"Step 2: build causal-conv1d {pins['causal-conv1d']} against that wheel", flush=True)
    if args.plan:
        return
    env = build_env()
    pip = [sys.executable, "-m", "pip"]
    subprocess.run(pip + ["install", "--only-binary=:all:", *wheels], check=True, env=env)
    # Avoid PEP 517 provisioning an unrelated torch build for the extension.
    subprocess.run(
        pip + ["install", "--no-build-isolation", "--no-deps", "--no-cache-dir", source],
        check=True,
        env=env,
    )
    subprocess.run(pip + ["check"], check=True, env=env)


if __name__ == "__main__":
    main()
