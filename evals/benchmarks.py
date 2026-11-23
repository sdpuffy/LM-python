"""Benchmark loaders (HumanEval, MBPP-sanitized, HumanEval-infilling), cached as JSONL.

Used both for decontaminating training data (pipeline/03_filter.py) and for evaluation.
"""
from __future__ import annotations

import gzip
import json
import urllib.request
from pathlib import Path

from pipeline.common import ROOT

CACHE = ROOT / "data" / "benchmarks"
INFILL_URL = "https://github.com/openai/human-eval-infilling/raw/master/data/HumanEval-{}.jsonl.gz"
INFILL_KINDS = {"single": "SingleLineInfilling", "multi": "MultiLineInfilling",
                "random": "RandomSpanInfilling", "random_light": "RandomSpanInfillingLight"}


def _cached(name: str, build) -> list[dict]:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{name}.jsonl"
    if not p.exists():
        rows = build()
        tmp = p.with_suffix(".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        tmp.replace(p)
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load_humaneval() -> list[dict]:
    """Fields: task_id, prompt, canonical_solution, test, entry_point."""
    def build():
        from datasets import load_dataset
        return [dict(r) for r in load_dataset("openai/openai_humaneval", split="test")]
    return _cached("humaneval", build)


def load_mbpp() -> list[dict]:
    """MBPP sanitized test split. Fields: task_id, prompt, code, test_list, test_imports."""
    def build():
        from datasets import load_dataset
        return [dict(r) for r in load_dataset("google-research-datasets/mbpp", "sanitized", split="test")]
    return _cached("mbpp_sanitized", build)


def load_humaneval_infilling(kind: str = "single") -> list[dict]:
    """Fields: task_id, prompt (prefix), suffix, canonical_solution (middle), test, entry_point."""
    def build():
        with urllib.request.urlopen(INFILL_URL.format(INFILL_KINDS[kind]), timeout=60) as r:
            data = gzip.decompress(r.read()).decode("utf-8")
        return [json.loads(l) for l in data.splitlines() if l.strip()]
    return _cached(f"humaneval_infill_{kind}", build)


def decontam_texts() -> list[str]:
    """Every benchmark string a training file must not overlap with."""
    texts = []
    for r in load_humaneval():
        texts += [r["prompt"], r["canonical_solution"], r["prompt"] + r["canonical_solution"]]
    for r in load_mbpp():
        texts += [r["prompt"], r["code"], "\n".join(r["test_list"])]
    return texts
