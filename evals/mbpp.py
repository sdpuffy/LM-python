"""MBPP (sanitized test split, 257 tasks): same protocol as evals/humaneval.py.

The prompt is a module docstring with the task description and the first test as an example
(the base-model format used by e.g. the StarCoder/Code Llama papers), followed by the model's code.

    python -m evals.mbpp --ckpt checkpoints/125m/final.pt --bin-dir data/bin
    python -m evals.mbpp --sanity
"""
from __future__ import annotations

import argparse
from pathlib import Path

from evals.benchmarks import load_mbpp
from evals.common import write_summary
from evals.humaneval import add_args, run_benchmark, sanity

STOPS = ["\nif __name__", "\nprint(", "\nassert", '\n"""', "\n\n\n\n"]


def mbpp_prompt(t: dict) -> str:
    return f'"""\n{t["prompt"]}\n{t["test_list"][0]}\n"""\n'


def mbpp_program(t: dict, completion: str) -> str:
    imports = "\n".join(t.get("test_imports") or [])
    tests = "\n".join(t["test_list"])
    return f"{imports}\n{completion}\n\n{tests}\n"


def main():
    ap = argparse.ArgumentParser()
    add_args(ap, "runs/eval/mbpp.json")
    args = ap.parse_args()
    tasks = load_mbpp()[:args.limit]
    for t in tasks:
        t["task_id"] = f"Mbpp/{t['task_id']}"
    if args.sanity:
        write_summary(sanity("mbpp", tasks, mbpp_program, lambda t: t["code"], args.timeout),
                      Path(args.out).with_name("mbpp_sanity.json"))
        return
    assert args.ckpt, "--ckpt required"
    run_benchmark("mbpp", tasks, mbpp_prompt, mbpp_program, STOPS, args)


if __name__ == "__main__":
    main()
