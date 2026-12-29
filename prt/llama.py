"""Load an authorized local Llama checkpoint, with a time-independent chat template."""

import hashlib
import json
from pathlib import Path

import torch

from .data import require

MODELS = json.loads(Path(__file__).with_name("llama.json").read_text())
SIZES = {"llama-3B": "Llama-3.2-3B-Instruct", "llama-8B": "Llama-3.1-8B-Instruct"}


def check_file(path, desc):
    size = desc["size"]
    if not path.is_file() or path.stat().st_size != size:
        return False
    # HF metadata identifies ordinary files by git blob, LFS shards by SHA256.
    h = hashlib.sha256() if "sha256" in desc else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == desc.get("sha256", desc.get("git_blob"))


def verify(folder, name):
    spec = MODELS[name]
    missing = [f for f, d in spec["files"].items() if not check_file(folder / f, d)]
    if missing:
        raise ValueError(f"{name} missing or modified files: {missing}")
    # Alternate tokenizer templates/adapters cannot shadow registered files.
    extra = {
        p.name
        for p in folder.iterdir()
        if p.name not in spec["files"]
        and (
            p.name.endswith((".pt", ".pth", ".json", ".safetensors", ".bin", ".py", ".jinja"))
            or p.name == "chat_templates"
        )
    }
    if extra:
        raise ValueError(f"unregistered files {sorted(extra)}")
    idx = json.loads((folder / "model.safetensors.index.json").read_text())
    assert set(idx["weight_map"].values()) == {
        f for f in spec["files"] if f.endswith(".safetensors")
    }

    return spec["revision"]


# Both public templates define this date as a fallback. Do not allow the day of
# execution to enter an embedding or a baseline prompt.
DATE = "26 Jul 2024"


class FixedChat:
    is_llama = True

    def __init__(self, tok):
        self.tok = tok

    def __getattr__(self, name):
        return getattr(self.tok, name)

    def __call__(self, *a, **kw):
        return self.tok(*a, **kw)

    def apply_chat_template(self, *a, **kw):
        kw.pop("enable_thinking", None)
        kw["date_string"] = DATE
        return self.tok.apply_chat_template(*a, **kw)


def configure_tokenizer(tok):
    if tok.pad_token_id is None:
        if "<|finetune_right_pad_id|>" not in tok.get_vocab():
            raise ValueError("official right pad token absent")
        tok.pad_token = "<|finetune_right_pad_id|>"
    tok.padding_side = "right"
    letters = [tok.encode(c, add_special_tokens=False) for c in "ABC"]
    if (
        not tok.is_fast
        or any(len(entry) != 1 for entry in letters)
        or len({entry[0] for entry in letters}) != 3
    ):
        raise ValueError("single-token ABC alternatives required")
    if tok.pad_token_id in (tok.eos_token_id, tok.bos_token_id, *[entry[0] for entry in letters]):
        raise ValueError("non-distinct padding")
    return [v[0] for v in letters]


def load(folder, size, device):
    from transformers import AutoTokenizer, LlamaForCausalLM

    from .encoder import Native

    name = SIZES[size]
    verify(Path(folder), name)
    tok = AutoTokenizer.from_pretrained(
        folder, local_files_only=True, trust_remote_code=False, use_fast=True
    )
    ids = configure_tokenizer(tok)
    lm = (
        LlamaForCausalLM.from_pretrained(
            folder,
            local_files_only=True,
            trust_remote_code=False,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
        )
        .eval()
        .requires_grad_(False)
        .to(device)
    )
    body = lm.model
    require(
        body.config.model_type == "llama"
        and len(body.layers) == (28 if size == "llama-3B" else 32),
        "Wrong Llama architecture",
    )
    require(
        sum(p.numel() for p in lm.parameters()) == MODELS[name]["bf16"], "Parameter count changed"
    )
    require(len(tok) <= body.embed_tokens.num_embeddings, "Unexpected Llama vocabulary")
    return (
        Native(body, start=len(body.layers) // 2).eval(),
        FixedChat(tok),
        lm.lm_head.weight[ids].float().cpu(),
    )
