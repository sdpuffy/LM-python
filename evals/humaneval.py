"""HumanEval: pass@1 (greedy) and pass@{1,10} from n samples at temperature T (unbiased estimator).

    python -m evals.humaneval --ckpt checkpoints/125m/final.pt --bin-dir data/bin
    python -m evals.humaneval --sanity          # canonical -> 100%, empty -> 0%, no model needed
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

from evals.benchmarks import load_humaneval
from evals.common import (generate_text, load_model, load_tok, pass_at_k, pick_device, write_jsonl,
                          write_summary)
from evals.execution import run_many

STOPS = ["\ndef ", "\nclass ", "\nif __name__", "\nprint(", "\n#"]


def he_prompt(t: dict) -> str:
    return t["prompt"]


def he_program(t: dict, completion: str) -> str:
    return f"{t['prompt']}{completion}\n\n{t['test']}\n\ncheck({t['entry_point']})\n"


def add_args(ap: argparse.ArgumentParser, default_out: str):
    ap.add_argument("--ckpt")
    ap.add_argument("--bin-dir", default="data/bin")
    ap.add_argument("--device", default=None)
    ap.add_argument("--n", type=int, default=20, help="samples per task for pass@k (0 = greedy only)")
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new", type=int, default=384)
    ap.add_argument("--limit", type=int, default=None, help="first N tasks only (smoke tests)")
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--rep-penalty", type=float, default=1.0, help="repetition penalty on generated tokens")
    ap.add_argument("--sanity", action="store_true", help="score canonical/empty solutions, no model")
    ap.add_argument("--out", default=default_out)


def sanity(name: str, tasks: list[dict], program, canonical, timeout: float) -> dict:
    res_c = run_many([program(t, canonical(t)) for t in tasks], timeout)
    res_e = run_many([program(t, "") for t in tasks], timeout)
    out = {"benchmark": name, "tasks": len(tasks),
           "canonical_pass": sum(r["passed"] for r in res_c) / len(tasks),
           "empty_pass": sum(r["passed"] for r in res_e) / len(tasks),
           "canonical_failures": [(t["task_id"], r["result"]) for t, r in zip(tasks, res_c) if not r["passed"]][:20]}
    return out


def run_benchmark(name: str, tasks: list[dict], prompt, program, stops: list[str], args) -> dict:
    device = pick_device(args.device)
    model, tok = load_model(args.ckpt, device), load_tok(args.bin_dir)
    t0 = time.time()
    rows = []
    for i, t in enumerate(tasks):
        p = prompt(t)
        greedy = generate_text(model, tok, p, 1, 0.0, 1.0, args.max_new, stops,
                               repetition_penalty=args.rep_penalty)[0]
        samples = []
        if args.n > 0:
            samples = generate_text(model, tok, p, args.n, args.temperature, args.top_p, args.max_new,
                                    stops, seed=args.seed + i, repetition_penalty=args.rep_penalty)
        rows.append({"task_id": t["task_id"], "prompt": p, "greedy": greedy, "samples": samples})
        if (i + 1) % 10 == 0:
            print(f"{name}: generated {i + 1}/{len(tasks)} ({time.time() - t0:.0f}s)", flush=True)

    flat = [(ri, c) for ri, r in enumerate(rows) for c in [r["greedy"], *r["samples"]]]
    results = run_many([program(tasks[ri], c) for ri, c in flat], args.timeout)
    it = iter(results)
    for r in rows:
        r["greedy_result"] = next(it)
        r["sample_results"] = [next(it) for _ in r["samples"]]

    summary = {"benchmark": name, "ckpt": str(args.ckpt), "tasks": len(rows),
               "pass@1_greedy": sum(r["greedy_result"]["passed"] for r in rows) / len(rows),
               "gen_seconds": round(time.time() - t0, 1), "rep_penalty": args.rep_penalty}
    if args.n > 0:
        for k in (1, 10):
            if k <= args.n:
                summary[f"pass@{k}_T{args.temperature}"] = sum(
                    pass_at_k(args.n, sum(x["passed"] for x in r["sample_results"]), k) for r in rows) / len(rows)
        summary.update(n=args.n, temperature=args.temperature, top_p=args.top_p)
    out = Path(args.out)
    write_jsonl(rows, out.with_suffix(".samples.jsonl"))
    write_summary(summary, out)
    return summary


def main():
    ap = argparse.ArgumentParser()
    add_args(ap, "runs/eval/humaneval.json")
    args = ap.parse_args()
    tasks = load_humaneval()[:args.limit]
    if args.sanity:
        write_summary(sanity("humaneval", tasks, he_program, lambda t: t["canonical_solution"], args.timeout),
                      Path(args.out).with_name("humaneval_sanity.json"))
        return
    assert args.ckpt, "--ckpt required"
    run_benchmark("humaneval", tasks, he_prompt, he_program, STOPS, args)


if __name__ == "__main__":
    main()
