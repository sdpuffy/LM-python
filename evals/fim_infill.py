"""HumanEval-infilling (Bavarian et al. 2022): greedy PSM infilling, exact match + pass@1.

Prompt: <fim_prefix> prefix <fim_suffix> suffix <fim_middle>  -> model generates middle until EOT
(the same PSM layout lm/fim.py uses in training).

For --kind single the middle is scored twice: as generated (up to EOT or --max-new), and cut after its
first newline (`*_line` keys). The model rarely emits EOT after a short middle (it trained on random
character spans), so the raw middle usually runs past the target line and breaks the program.
--rescore SAMPLES_JSONL recomputes the summary from a previous run's samples, without a model.

    python -m evals.fim_infill --ckpt checkpoints/125m/final.pt --bin-dir data/bin --kind single
    python -m evals.fim_infill --sanity --kind single
    python -m evals.fim_infill --kind single --rescore runs/eval/fim_single.samples.jsonl
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from evals.benchmarks import INFILL_KINDS, load_humaneval_infilling
from evals.common import generate_ids, load_model, load_tok, pick_device, write_jsonl, write_summary
from evals.execution import run_many
from lm.fim import assemble


def program(t: dict, middle: str) -> str:
    return f"{t['prompt']}{middle}{t['suffix']}\n\n{t['test']}\n\ncheck({t['entry_point']})\n"


def first_line(middle: str) -> str:
    """The middle up to and including its first newline (single-line targets end with one)."""
    i = middle.find("\n")
    return middle if i == -1 else middle[:i + 1]


def score(tasks: list[dict], rows: list[dict], kind: str, timeout: float) -> dict:
    """Execute and score rows (task_id, middle, target) in place; return the summary metrics."""
    variants = [("", lambda m: m)] + ([("_line", first_line)] if kind == "single" else [])
    out = {"tasks": len(rows)}
    for suffix, cut in variants:
        results = run_many([program(t, cut(r["middle"])) for t, r in zip(tasks, rows)], timeout)
        for r, res in zip(rows, results):
            r[f"exact{suffix}"] = cut(r["middle"]).strip() == r["target"].strip()
            r[f"result{suffix}"] = res
        out[f"exact_match{suffix}"] = sum(r[f"exact{suffix}"] for r in rows) / len(rows)
        out[f"pass@1{suffix}"] = sum(r[f"result{suffix}"]["passed"] for r in rows) / len(rows)
    return out


def prompt_ids(tok, t: dict) -> list[int]:
    pre = tok.encode(t["prompt"], add_special_tokens=False).ids
    suf = tok.encode(t["suffix"], add_special_tokens=False).ids
    return assemble("psm", pre, [], suf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--bin-dir", default="data/bin")
    ap.add_argument("--device", default=None)
    ap.add_argument("--kind", default="single", choices=sorted(INFILL_KINDS))
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--rescore", default=None, help="samples.jsonl of a previous run; no model needed")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = Path(args.out or f"runs/eval/fim_{args.kind}.json")
    tasks = load_humaneval_infilling(args.kind)[:args.limit]

    if args.sanity:
        res_c = run_many([program(t, t["canonical_solution"]) for t in tasks], args.timeout)
        res_e = run_many([program(t, "") for t in tasks], args.timeout)
        write_summary({"benchmark": f"fim_{args.kind}", "tasks": len(tasks),
                       "canonical_pass": sum(r["passed"] for r in res_c) / len(tasks),
                       "empty_pass": sum(r["passed"] for r in res_e) / len(tasks)},
                      out.with_name(f"fim_{args.kind}_sanity.json"))
        return

    if args.rescore:
        by_id = {t["task_id"]: t for t in tasks}
        rows = [json.loads(line) for line in open(args.rescore, encoding="utf-8")]
        rows = [{k: r[k] for k in ("task_id", "middle", "target")} for r in rows]
        summary = score([by_id[r["task_id"]] for r in rows], rows, args.kind, args.timeout)
        write_jsonl(rows, out.with_suffix(".samples.jsonl"))
        write_summary({"benchmark": f"fim_{args.kind}", "rescored_from": args.rescore, **summary}, out)
        return

    assert args.ckpt, "--ckpt required"
    device = pick_device(args.device)
    model, tok = load_model(args.ckpt, device), load_tok(args.bin_dir)
    t0 = time.time()
    rows = []
    for i, t in enumerate(tasks):
        ids = generate_ids(model, prompt_ids(tok, t), 1, 0.0, 1.0, args.max_new)[0]
        rows.append({"task_id": t["task_id"], "middle": tok.decode(ids), "target": t["canonical_solution"]})
        if (i + 1) % 100 == 0:
            print(f"fim_{args.kind}: {i + 1}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)
    gen_seconds = round(time.time() - t0, 1)
    summary = score(tasks, rows, args.kind, args.timeout)
    write_jsonl(rows, out.with_suffix(".samples.jsonl"))
    write_summary({"benchmark": f"fim_{args.kind}", "ckpt": str(args.ckpt), **summary,
                   "gen_seconds": gen_seconds}, out)


if __name__ == "__main__":
    main()
