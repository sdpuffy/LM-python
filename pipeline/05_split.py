"""Stage 05: repo-level 80/10/10 split by xxhash(repo_name) % 100.

    python -m pipeline.05_split [--data-root data_dry]

Streams shard by shard (the corpus doesn't fit in RAM); docs are shuffled within each output shard.
Global order doesn't matter much because training samples random windows from the token arrays.
No repo straddles splits; dedup already ran on the whole corpus so near-dupes can't cross either.
"""
from __future__ import annotations

import argparse

import numpy as np
import pyarrow as pa
import xxhash

from pipeline.common import (data_dir, get_logger, list_shards, load_config, read_shard,
                             write_json, write_shard)

log = get_logger("split")
SPLITS = ("train", "val", "test")


def bucket(repo: str) -> int:
    return xxhash.xxh64_intdigest(repo.encode("utf-8", "surrogatepass")) % 100


def assign(repo: str, sc: dict) -> str:
    b = bucket(repo)
    if b < sc["train"]:
        return "train"
    if b < sc["train"] + sc["val"]:
        return "val"
    return "test"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    sc = cfg["split"]
    assert sc["train"] + sc["val"] + sc["test"] == 100
    src = data_dir(cfg, "dedup", root=args.data_root)
    outs = {s: data_dir(cfg, "split", s, root=args.data_root) for s in SPLITS}
    for d in outs.values():
        for old in d.glob("*.parquet"):
            old.unlink()

    rng = np.random.default_rng(cfg["seed"])
    report = {s: {"docs": 0, "bytes": 0} for s in SPLITS}
    repos = {s: set() for s in SPLITS}
    for i, shard in enumerate(list_shards(src, "dedup_*.parquet")):
        t = read_shard(shard)
        names = t["repo_name"].to_pylist()
        labels = np.array([assign(r, sc) for r in names])
        for s in SPLITS:
            part = t.filter(pa.array(labels == s))
            if len(part) == 0:
                continue
            part = part.take(pa.array(rng.permutation(len(part))))
            write_shard(part, outs[s] / f"{s}_{i:05d}.parquet")
            report[s]["docs"] += len(part)
            report[s]["bytes"] += sum(len(x.encode("utf-8", "surrogatepass")) for x in part["content"].to_pylist())
            repos[s].update(part["repo_name"].to_pylist())

    tot = sum(v["docs"] for v in report.values())
    for s in SPLITS:
        report[s]["repos"] = len(repos[s])
        report[s]["frac_docs"] = report[s]["docs"] / max(1, tot)
    assert not (repos["train"] & repos["val"]) and not (repos["train"] & repos["test"]) \
        and not (repos["val"] & repos["test"]), "repo leaked across splits"
    write_json(report, data_dir(cfg, "split", root=args.data_root) / "report.json")
    log.info("split: %s", report)


if __name__ == "__main__":
    main()
