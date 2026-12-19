"""Shared eval helpers: checkpoint/tokenizer loading, text generation with stop sequences, pass@k."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from lm.model import GPT, GPTConfig
from lm.tokenizer import EOT_ID, load as load_tokenizer


def pick_device(name: str | None = None) -> torch.device:
    if name:
        return torch.device(name)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(ckpt: str | Path, device: torch.device | None = None) -> GPT:
    """Load a GPT from a checkpoint written by lm/train.py save()."""
    device = device or pick_device()
    ck = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**ck["model_config"]))
    sd = {k.removeprefix("_orig_mod.").removeprefix("module."): v for k, v in ck["model"].items()}
    model.load_state_dict(sd)
    model.to(device).eval()
    if device.type == "cuda":  # inference in half precision on GPU
        bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(device)[0] >= 8
        model.to(torch.bfloat16 if bf16 else torch.float16)
    return model


def load_tok(bin_dir: str | Path):
    return load_tokenizer(Path(bin_dir) / "tokenizer.json")


def truncate_at_stops(text: str, stops: list[str]) -> str:
    cut = len(text)
    for s in stops:
        i = text.find(s)
        if i != -1:
            cut = min(cut, i)
    return text[:cut]


def cut_at_eot(ids: list[int]) -> list[int]:
    return ids[:ids.index(EOT_ID)] if EOT_ID in ids else ids


@torch.no_grad()
def generate_ids(model: GPT, prompt_ids: list[int], n: int = 1, temperature: float = 0.0,
                 top_p: float = 1.0, max_new: int = 256, stop_fn=None, seed: int = 0,
                 repetition_penalty: float = 1.0) -> list[list[int]]:
    """Generate n continuations of prompt_ids (left-truncated to fit ctx_len). Each is cut at EOT."""
    device = next(model.parameters()).device
    keep = max(1, model.cfg.ctx_len - max_new)
    prompt_ids = prompt_ids[-keep:]
    idx = torch.tensor([prompt_ids] * n, dtype=torch.long, device=device)
    g = None
    if temperature > 0:
        g = torch.Generator(device=device)
        g.manual_seed(seed)
    out = model.generate(idx, max_new, temperature=temperature, top_p=top_p, stop_ids={EOT_ID},
                         stop_fn=stop_fn if n == 1 else None, generator=g, repetition_penalty=repetition_penalty)
    return [cut_at_eot(row) for row in out.tolist()]


def generate_text(model: GPT, tok, prompt: str, n: int = 1, temperature: float = 0.0, top_p: float = 1.0,
                  max_new: int = 256, stops: list[str] | None = None, seed: int = 0,
                  prompt_ids: list[int] | None = None, repetition_penalty: float = 1.0) -> list[str]:
    """Generate n completions of `prompt` (or raw prompt_ids), truncated at EOT and stop strings."""
    stops = stops or []
    if prompt_ids is None:
        prompt_ids = tok.encode(prompt, add_special_tokens=False).ids

    def stop_fn(new_ids):  # early exit for single-sequence decoding; check every 8 tokens
        if not stops or len(new_ids) % 8:
            return False
        return truncate_at_stops(tok.decode(new_ids), stops) != tok.decode(new_ids)

    rows = generate_ids(model, prompt_ids, n, temperature, top_p, max_new, stop_fn, seed, repetition_penalty)
    return [truncate_at_stops(tok.decode(r), stops) for r in rows]


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator 1 - C(n-c, k) / C(n, k) (Chen et al. 2021)."""
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def write_jsonl(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_summary(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    print(json.dumps(obj, indent=2))
