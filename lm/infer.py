"""Run an exported pycodelm model (see lm/export.py): code completion and fill-in-the-middle.

    python -m lm.infer MODEL_DIR --prompt "def fib(n):"
    python -m lm.infer MODEL_DIR --file snippet.py            # completes the file, or fills <FILL> if present
    python -m lm.infer MODEL_DIR --file snippet.py --only-new # print only the generated text

In Python:
    from lm.infer import load, complete, infill
    model, tok = load("dist/model/pycodelm-125m-fim")
    infill(model, tok, prefix="def add(a, b):\\n", suffix="\\n\\nprint(add(1, 2))\\n")

Infilling works best when the gap is one or a few whole lines and the prefix ends with a newline:
that is what the FIM fine-tune trained on.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

from lm.fim import assemble
from lm.model import GPT, GPTConfig
from lm.tokenizer import EOT_ID, load as load_tokenizer

FILL = "<FILL>"


def load(model_dir: str | Path, device: str | None = None):
    """Load (model, tokenizer). GPU: fp16/bf16; CPU: fp32."""
    model_dir = Path(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    model = GPT(GPTConfig(**cfg["model"]))
    missing, unexpected = model.load_state_dict(
        {k: v.float() for k, v in load_file(str(model_dir / "model.safetensors")).items()}, strict=False)
    assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(dev).eval()
    if dev.type == "cuda":
        bf16 = torch.cuda.is_bf16_supported() and torch.cuda.get_device_capability(dev)[0] >= 8
        model.to(torch.bfloat16 if bf16 else torch.float16)
    return model, load_tokenizer(model_dir / "tokenizer.json")


@torch.no_grad()
def _generate(model: GPT, tok, ids: list[int], max_new: int, temperature: float, top_p: float,
              seed: int, stops: list[str] | None, repetition_penalty: float = 1.0) -> str:
    keep = max(1, model.cfg.ctx_len - max_new)
    ids = ids[-keep:]  # left-truncate long prompts
    dev = next(model.parameters()).device
    g = None
    if temperature > 0:
        g = torch.Generator(device=dev)
        g.manual_seed(seed)

    def stop_fn(new_ids):
        return bool(stops) and len(new_ids) % 8 == 0 and any(s in tok.decode(new_ids) for s in stops)

    out = model.generate(torch.tensor([ids], device=dev), max_new, temperature=temperature, top_p=top_p,
                         stop_ids={EOT_ID}, stop_fn=stop_fn, generator=g,
                         repetition_penalty=repetition_penalty)[0].tolist()
    out = out[:out.index(EOT_ID)] if EOT_ID in out else out
    text = tok.decode(out)
    for s in stops or []:
        i = text.find(s)
        if i != -1:
            text = text[:i]
    return text


def complete(model, tok, prompt: str, max_new: int = 128, temperature: float = 0.0, top_p: float = 1.0,
             seed: int = 0, stops: list[str] | None = None, repetition_penalty: float = 1.0) -> str:
    """Continue `prompt`; returns only the new text."""
    ids = tok.encode(prompt, add_special_tokens=False).ids
    return _generate(model, tok, ids, max_new, temperature, top_p, seed, stops, repetition_penalty)


def infill(model, tok, prefix: str, suffix: str, max_new: int = 128, temperature: float = 0.0,
           top_p: float = 1.0, seed: int = 0) -> str:
    """Generate the middle between `prefix` and `suffix` (PSM format); returns only the middle."""
    pre = tok.encode(prefix, add_special_tokens=False).ids
    suf = tok.encode(suffix, add_special_tokens=False).ids
    return _generate(model, tok, assemble("psm", pre, [], suf), max_new, temperature, top_p, seed, None)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--prompt", help="text to complete (may contain <FILL>)")
    src.add_argument("--file", type=Path, help="file to complete, or to fill at its first <FILL>")
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="repetition penalty for completion")
    ap.add_argument("--stop", action="append", help="stop string for completion (repeatable)")
    ap.add_argument("--only-new", action="store_true", help="print only the generated text")
    ap.add_argument("--device")
    args = ap.parse_args()

    text = args.prompt if args.prompt is not None else args.file.read_text(encoding="utf-8")
    model, tok = load(args.model_dir, args.device)
    kw = dict(max_new=args.max_new, temperature=args.temperature, top_p=args.top_p, seed=args.seed)
    if FILL in text:
        prefix, suffix = text.split(FILL, 1)
        new = infill(model, tok, prefix, suffix, **kw)
        full = prefix + new + suffix
    else:
        new = complete(model, tok, text, stops=args.stop, repetition_penalty=args.rep_penalty, **kw)
        full = text + new
    sys.stdout.reconfigure(errors="backslashreplace")
    print(new if args.only_new else full)


if __name__ == "__main__":
    main()
