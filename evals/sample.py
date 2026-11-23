"""Qualitative samples + syntactic validity rate (fraction that ast.parse).

Unconditional samples start from <|endoftext|> (document start); prompted samples continue the
built-in code prompts below (or --prompt).

    python -m evals.sample --ckpt checkpoints/30m/final.pt --bin-dir data/bin --n 32
"""
from __future__ import annotations

import argparse
import ast
import sys
from pathlib import Path

from evals.common import generate_ids, load_model, load_tok, pick_device, write_jsonl, write_summary
from lm.tokenizer import EOT_ID

PROMPTS = [
    "import numpy as np\n\n\ndef moving_average(x, w):\n",
    "class Stack:\n    def __init__(self):\n",
    "def fibonacci(n: int) -> int:\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "import argparse\n\n\ndef main():\n    parser = argparse.ArgumentParser(",
]


def parses(src: str) -> bool:
    try:
        ast.parse(src)
        return True
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--bin-dir", default="data/bin")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n", type=int, default=32, help="unconditional samples")
    ap.add_argument("--per-prompt", type=int, default=4)
    ap.add_argument("--prompt", action="append", default=None)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/eval/samples.json")
    args = ap.parse_args()

    device = pick_device(args.device)
    model, tok = load_model(args.ckpt, device), load_tok(args.bin_dir)
    rows = []
    for i in range(0, args.n, 8):
        for ids in generate_ids(model, [EOT_ID], min(8, args.n - i), args.temperature, args.top_p,
                                args.max_new, seed=args.seed + i):
            text = tok.decode(ids)
            rows.append({"prompt": "", "text": text, "complete": len(ids) < args.max_new, "parses": parses(text)})
    for pi, p in enumerate(args.prompt or PROMPTS):
        pids = tok.encode(p, add_special_tokens=False).ids
        for ids in generate_ids(model, pids, args.per_prompt, args.temperature, args.top_p, args.max_new,
                                seed=args.seed + 1000 + pi):
            text = p + tok.decode(ids)
            rows.append({"prompt": p, "text": text, "complete": len(ids) < args.max_new, "parses": parses(text)})

    uncond = [r for r in rows if not r["prompt"]]
    finished = [r for r in rows if r["complete"]]
    out = Path(args.out)
    write_jsonl(rows, out.with_suffix(".samples.jsonl"))
    write_summary({"ckpt": str(args.ckpt), "samples": len(rows),
                   "parse_rate_all": sum(r["parses"] for r in rows) / max(1, len(rows)),
                   "parse_rate_unconditional": sum(r["parses"] for r in uncond) / max(1, len(uncond)),
                   "parse_rate_finished": sum(r["parses"] for r in finished) / max(1, len(finished)),
                   "finished_frac": len(finished) / max(1, len(rows))}, out)
    sys.stdout.reconfigure(errors="backslashreplace")  # samples may hold chars the console can't encode
    for r in rows[:2] + [r for r in rows if r["prompt"]][:2]:
        print("-" * 60 + "\n" + r["text"][:800])


if __name__ == "__main__":
    main()
