"""Held-out loss, perplexity and bits-per-byte on a token split.

bits/byte = (mean nats/token / ln 2) * (tokens / bytes), with tokens/bytes = 1 / bytes_per_token
from meta.json (EOTs excluded, matching how bytes_per_token is computed). Use val for development;
`--split test` only for the final report.

    python -m evals.ppl --ckpt checkpoints/30m/final.pt --bin-dir data/bin [--split val] [--fim]
"""
from __future__ import annotations

import argparse
import json
import math
from contextlib import nullcontext
from pathlib import Path

import torch

from evals.common import load_model, pick_device, write_summary
from lm.data import sequential_windows


@torch.no_grad()
def mean_loss(model, path: Path, ctx_len: int, batch: int, max_batches: int | None, device) -> tuple[float, int]:
    total, n_tok = 0.0, 0
    amp = torch.autocast("cuda", dtype=next(model.parameters()).dtype) if device.type == "cuda" else nullcontext()
    for x, y in sequential_windows(path, ctx_len, batch, max_batches):
        with amp:
            _, loss = model(x.to(device), y.to(device))
        total += loss.item() * y.numel()
        n_tok += y.numel()
    return total / max(1, n_tok), n_tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bin-dir", default="data/bin")
    ap.add_argument("--split", default="val", choices=["val", "test", "train"])
    ap.add_argument("--fim", action="store_true", help="also score {split}_fim.bin")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--ctx-len", type=int, default=None, help="default: model ctx_len")
    ap.add_argument("--max-batches", type=int, default=None, help="cap (default: whole split)")
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    device = pick_device(args.device)
    model = load_model(args.ckpt, device)
    bin_dir = Path(args.bin_dir)
    meta = json.loads((bin_dir / "meta.json").read_text(encoding="utf-8"))
    bpt = meta["splits"][args.split]["bytes_per_token"]
    ctx = args.ctx_len or model.cfg.ctx_len

    res = {"ckpt": str(args.ckpt), "split": args.split, "ctx_len": ctx, "bytes_per_token": bpt}
    names = [args.split] + ([f"{args.split}_fim"] if args.fim else [])
    for name in names:
        loss, n = mean_loss(model, bin_dir / f"{name}.bin", ctx, args.batch, args.max_batches, device)
        res[name] = {"loss": loss, "ppl": math.exp(loss), "bits_per_byte": loss / math.log(2) / bpt,
                     "tokens_scored": n}
    write_summary(res, Path(args.out or f"runs/eval/ppl_{args.split}.json"))


if __name__ == "__main__":
    main()
