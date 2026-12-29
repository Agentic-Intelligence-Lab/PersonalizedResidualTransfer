"""End-to-end CPU test with synthetic users and a random, narrow decoder."""

import argparse
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from prt.encoder import Native
from prt.run import execute


def cpu_qwen_types():
    """Use the PyTorch reference operations in this CPU-only test process."""
    # Transformers chooses implementations at import time, before seeing a tensor.
    # Its fast convolution and gated delta kernels require a CUDA tensor.
    missing = [name for name in ("fla", "causal_conv1d") if name not in sys.modules]
    try:
        for name in missing:
            sys.modules[name] = None
        from transformers.models.qwen3_5.modeling_qwen3_5 import (
            Qwen3_5TextConfig,
            Qwen3_5TextModel,
        )

        return Qwen3_5TextConfig, Qwen3_5TextModel
    finally:
        for name in missing:
            sys.modules.pop(name, None)


def backbone(small, llama=False):
    Qwen3_5TextConfig, Qwen3_5TextModel = cpu_qwen_types()
    torch.manual_seed(311)
    layers = 24 if small else 32
    config = Qwen3_5TextConfig(
        vocab_size=128,
        hidden_size=128,
        intermediate_size=160,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        max_position_embeddings=512,
        pad_token_id=0,
        rope_parameters={
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 1.0,
            "mrope_section": [4, 6, 6],
        },
    )
    if llama:
        from transformers import LlamaConfig, LlamaModel

        layers = 28 if small else 32
        body = LlamaModel(
            LlamaConfig(
                vocab_size=128,
                hidden_size=128,
                intermediate_size=160,
                num_hidden_layers=layers,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=512,
                pad_token_id=0,
            )
        ).eval()
    else:
        body = Qwen3_5TextModel(config).eval()
    native = Native(body, start=layers // 2).eval()
    vocab = [
        "[PAD]",
        "[UNK]",
        "A",
        "B",
        "C",
        "short",
        "long",
        "article",
        "cause",
        "today",
        "reason",
        "extra",
        "detail",
        "brief",
        "only",
        "summary",
        "news",
        "story",
        "of",
        "topic",
        "from",
        "request",
        "explain",
        "example",
        "context",
        "local",
        "global",
        "\n",
    ] + [str(i) for i in range(100)]
    tok = Tokenizer(models.WordLevel({word: i for i, word in enumerate(vocab)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]")
    tokenizer.add_tokens(["\n"])
    tokenizer.chat_template = """{% for m in messages %}{{ '<|im_start|>' + m['role'] + ' ' + m['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant ' }}{% endif %}"""
    if llama:
        from prt.llama import FixedChat

        tokenizer.bos_token = "[UNK]"
        tokenizer.chat_template = """{{bos_token}}{% for m in messages %}{{ '<|start_header_id|>' + m['role'] + '<|end_header_id|> ' + m['content'] + ' ' }}{% endfor %}{% if add_generation_prompt %}{{ '<|start_header_id|>assistant<|end_header_id|> ' }}{% endif %}"""
        tokenizer = FixedChat(tokenizer)
    return native, tokenizer, torch.randn(3, 128) * 0.04


def write(root, role, field, records):
    path = root / ("fit" if role == "fit" else "evaluation") / "prb" / f"arena_{role}_{field}.jsonl"
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in records))


def examples(root, role, people):
    histories, targets, labels = [], [], []
    for i in people:
        person = f"user-{i}"
        refs = []
        for j in range(5):
            query = j == 4
            key = f"{person}-{role if query else 'past'}-{j}"
            context = f"request {i} topic {j} {'explain' if j % 2 else 'brief'}"
            if query:
                context += " " + role
            options = [f"short news from {i}", f"long story from {i} with extra detail {j}"]
            reverse = (i + j) % 3 == 0
            if reverse:
                options.reverse()
            row = dict(person=person, key=key, session=key, context=context, responses=options)
            choice = int(bool(i % 2) ^ reverse)
            if query:
                targets.append({"target": row, "person": person, "history": refs})
                if role == "fit":
                    labels.append({"key": key, "chosen": choice})
            else:
                histories.append({**row, "chosen": choice})
                refs.append(key)
    write(root, role, "histories", histories)
    write(root, role, "targets", targets)
    if role == "fit":
        write(root, role, "labels", labels)


def run(root, small=True, llama=False, offload=None):
    root.mkdir(exist_ok=True)
    data = root / "data"
    output = root / "run"
    assert not data.exists() and not output.exists()
    examples(data, "fit", range(20))
    options = SimpleNamespace(
        dataset="arena",
        method="r640",
        command="train",
        data=data,
        output=output,
        custom=True,
        size="tiny-"
        + (("llama-3B" if small else "llama-8B") if llama else ("0.8B" if small else "4B")),
        arm="ABC",
        offload_kv=(llama and not small) if offload is None else offload,
    )
    native = backbone(small, llama)
    before = native[0].body.embed_tokens.weight.detach().clone()
    execute(options, native)
    assert not (data / "evaluation").exists()
    assert torch.equal(before, native[0].body.embed_tokens.weight)
    assert all(not p.requires_grad and p.grad is None for p in native[0].parameters())
    examples(data, "seen", range(3))
    examples(data, "unseen", range(22, 25))
    options.command = "predict"
    execute(options, backbone(small, llama))
    name = "ABC"
    state = torch.load(output / name / "weights.pt", weights_only=True)
    records = [
        json.loads(s) for s in (output / name / "predictions.jsonl").read_text().splitlines()
    ]
    assert len(records) == 6 and len({r["key"] for r in records}) == 6
    assert all(
        len(r["margin"]) == 3 and r["chosen"] == [int(v < 0) for v in r["margin"]] for r in records
    )
    assert len(state["scopes"]) == 5
    for scope in state["scopes"].values():
        assert len(scope["updates"]) == 3
        assert all(u["audit"]["participants"] > 0 for u in scope["updates"])
    print("PASS fresh fit, checkpoint reload and blind prediction")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", type=Path)
    parser.add_argument("--llama", action="store_true")
    parser.add_argument("--depth", choices=[24, 28, 32], type=int, default=24)
    args = parser.parse_args()
    if args.llama and args.depth == 24:
        parser.error("Use --llama --depth 28 or 32")
    if not args.llama and args.depth == 28:
        parser.error("28 layers requires --llama")
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        run(args.keep or Path(tmp), args.depth != 32, args.llama)
