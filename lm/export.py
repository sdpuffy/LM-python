"""Export a training checkpoint to a self-contained model folder.

    python -m lm.export --ckpt runs/kaggle_125m_ft/ckpt/final.pt --tokenizer data/bin/tokenizer.json \
        --out dist/model/pycodelm-125m-fim --card release/MODEL_CARD.md

Writes:
  model.safetensors  weights only (no optimizer state), fp16 by default; the tied lm_head is left out
  config.json        model config, special-token ids, FIM format, provenance
  tokenizer.json     copied as is
  README.md          the model card, if --card is given
Load it with lm.infer.load(out_dir).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file

from lm.tokenizer import SPECIALS, load as load_tokenizer

DTYPES = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}
TIED = "lm_head.weight"


def clean_state_dict(sd: dict) -> dict:
    return {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in sd.items()}


def export(ckpt: Path, tokenizer: Path, out: Path, dtype: str = "fp16", card: Path | None = None) -> dict:
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    sd = clean_state_dict(ck["model"])
    sd.pop(TIED, None)  # tied to tok_emb.weight; safetensors refuses shared tensors
    sd = {k: v.to(DTYPES[dtype]).contiguous() for k, v in sd.items()}

    tok = load_tokenizer(tokenizer)
    ids = {s: tok.token_to_id(s) for s in SPECIALS}
    assert list(ids.values()) == list(range(len(SPECIALS))), f"unexpected special-token ids {ids}"
    assert tok.get_vocab_size() == ck["model_config"]["vocab_size"], "tokenizer / model vocab mismatch"

    out.mkdir(parents=True, exist_ok=True)
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt"})
    shutil.copyfile(tokenizer, out / "tokenizer.json")
    cfg = {
        "architecture": "pycodelm GPT (RoPE, RMSNorm, SwiGLU, tied embeddings)",
        "model": ck["model_config"],
        "dtype": dtype,
        "tied_embeddings": True,
        "special_tokens": ids,
        "fim": {"format": "psm", "template": "<|fim_prefix|>{prefix}<|fim_suffix|>{suffix}<|fim_middle|>",
                "stop": "<|endoftext|>"},
        "source": {"checkpoint": ckpt.as_posix(), "step": ck.get("step"),
                   "train_data": ck.get("config", {}).get("data", {}).get("train")},
        "num_params": sum(v.numel() for v in sd.values()),
    }
    (out / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    if card:
        shutil.copyfile(card, out / "README.md")
    sha = hashlib.sha256((out / "model.safetensors").read_bytes()).hexdigest()
    return {"out": str(out), "num_params": cfg["num_params"], "dtype": dtype,
            "bytes": (out / "model.safetensors").stat().st_size, "sha256": sha}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--dtype", choices=sorted(DTYPES), default="fp16")
    ap.add_argument("--card", type=Path, help="model card markdown, copied to README.md")
    args = ap.parse_args()
    print(json.dumps(export(args.ckpt, args.tokenizer, args.out, args.dtype, args.card), indent=2))


if __name__ == "__main__":
    main()
