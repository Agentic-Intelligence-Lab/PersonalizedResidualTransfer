"""Check the single Linux CUDA environment for all four PRT backbones."""

import argparse
import platform
import re
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parent


def locked_versions(path):
    pins = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("torch @ "):
            wheel = unquote(line.split("#", 1)[0].split("/")[-1])
            match = re.fullmatch(
                r"torch-([0-9.]+\+cu128)-cp311-cp311-manylinux_2_28_x86_64.whl", wheel
            )
            if not match or not re.search(r"#sha256=[a-f0-9]{64}$", line):
                raise ValueError("Unexpected PyTorch wheel or missing SHA-256")
            name, wanted = "torch", match[1]
        elif line.startswith("causal-conv1d @ "):
            match = re.fullmatch(
                r"causal-conv1d @ https://files[.]pythonhosted[.]org/packages/[a-f0-9/]+/"
                r"causal_conv1d-([0-9.]+)[.]tar[.]gz#sha256=[a-f0-9]{64}",
                line,
            )
            if not match:
                raise ValueError("Unexpected convolution source or missing SHA-256")
            name, wanted = "causal-conv1d", match[1]
        else:
            name, wanted = line.split("==")
        if name in pins:
            raise ValueError(f"Duplicate requirement {name}")
        pins[name] = wanted
    for name in ("torch", "transformers", "fla-core", "flash-linear-attention", "causal-conv1d"):
        if name not in pins:
            raise ValueError(f"Missing requirement {name}")
    if pins["flash-linear-attention"] != pins["fla-core"]:
        raise ValueError("FLA core and model packages must agree")
    return pins


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--no-device",
        action="store_true",
        help="Verify the same packages and imports without exercising the GPU",
    )
    args = parser.parse_args()
    if not __debug__:
        raise SystemExit("Enable Python assertions.")
    py = (ROOT / ".python-version").read_text().strip()
    print("Python", platform.python_version(), platform.system(), platform.machine())
    errors = []
    if platform.python_implementation() != "CPython" or platform.python_version() != py:
        errors.append(f"Expected CPython {py}")
    if sys.platform != "linux" or platform.machine() != "x86_64":
        errors.append("The installed wheel set requires Linux x86_64")
    pins = locked_versions(ROOT / "requirements.txt")
    for name, wanted in pins.items():
        try:
            got = version(name)
        except PackageNotFoundError:
            got = "absent"
        if name == "torch" and got == wanted.split("+")[0]:
            # Some package managers omit the local CUDA tag from distribution metadata.
            import torch

            got = str(torch.__version__)
        if got != wanted:
            errors.append(f"{name} expected {wanted}, got {got}")
    for name in ("flash-attn", "kernels"):
        try:
            installed = version(name)
        except PackageNotFoundError:
            continue
        errors.append(f"{name} {installed} can change the execution path. Use a fresh venv.")
    if errors:
        raise SystemExit("\n".join(errors))
    import pyarrow.parquet
    import torch
    from transformers import LlamaForCausalLM, Qwen3_5ForConditionalGeneration

    from prt import encoder, llama

    print("Imports", pyarrow.parquet.__name__, encoder.__name__, llama.__name__)
    print("Adapters", LlamaForCausalLM.__name__, Qwen3_5ForConditionalGeneration.__name__)
    if torch.version.cuda != "12.8" or str(torch.__version__) != pins["torch"]:
        raise SystemExit("Unexpected Torch build or CUDA runtime")
    print(f"PASS {len(pins)} locked packages and both adapter imports")
    if args.no_device:
        print("Device check skipped")
        return
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("A visible BF16-capable GPU is required.")
    cudnn = torch.backends.cudnn.version()
    print("GPU", torch.cuda.get_device_name(), "cuDNN", cudnn)
    if cudnn != 91002:
        raise SystemExit("Unexpected cuDNN runtime. Check the library search path.")
    # The pinned Transformers release can select the reference implementation
    # after an import error. Package versions alone cannot detect this.
    import inspect

    from causal_conv1d import causal_conv1d_fn
    from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

    for wrapper, expected in (
        (qwen.causal_conv1d_fn, causal_conv1d_fn),
        (qwen.torch_chunk_gated_delta_rule, chunk_gated_delta_rule),
    ):
        selected = inspect.getclosurevars(wrapper).nonlocals.get("implementation")
        if selected is not expected:
            raise SystemExit(f"Unexpected Qwen implementation for {expected.__name__}")
        print("Kernel", expected.__module__, expected.__name__)
    raw = torch.ones((16, 16), dtype=torch.bfloat16, device="cuda")
    if not (raw @ raw == 16).all().item():
        raise SystemExit("BF16 matrix check failed")
    print("PASS unified GPU runtime")


if __name__ == "__main__":
    main()
