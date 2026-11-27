"""Stage 03: hard heuristic filters + benchmark decontamination, per raw shard (multiprocess).

    python -m pipeline.03_filter [--data-root data_dry] [--no-decontam]

Writes data/filtered/filt_*.parquet (+ a per-shard stats sidecar, so the stage is resumable) and
data/filtered/report.json with per-rule rejection counts/bytes aggregated over all shards.
"""
from __future__ import annotations

import argparse
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import pyarrow as pa

from pipeline import filters
from pipeline.common import (DOC_SCHEMA, data_dir, get_logger, list_shards, load_config,
                             n_workers, read_json, read_shard, write_json, write_shard)

log = get_logger("filter")

_CFG: dict = {}
_DECON: filters.Decontaminator | None = None


def _init(cfg: dict, decon_texts: list[str]):
    global _CFG, _DECON
    _CFG = cfg
    _DECON = filters.Decontaminator(decon_texts, cfg["decontam_ngram"]) if decon_texts else None


def _nbytes(s: str) -> int:
    return len(s.encode("utf-8", "surrogatepass"))


def _process(job: tuple[str, str]) -> dict:
    src, dst = job
    t = read_shard(Path(src))
    n_in = len(t)
    keep, rej, rej_bytes = [], Counter(), Counter()
    in_bytes = kept_bytes = 0
    rows = t.to_pylist()
    del t  # don't hold the Arrow table and its Python copy at once
    for row in rows:
        text = row["content"]
        nb = _nbytes(text or "")
        in_bytes += nb
        reason = filters.check(text, row["path"], _CFG) if text else "empty"
        if reason is None and _DECON is not None and _DECON.contaminated(text):
            reason = "decontam"
        if reason is None:
            keep.append(row)
            kept_bytes += nb
        else:
            rej[reason] += 1
            rej_bytes[reason] += nb
    del rows
    stats = {"in": n_in, "in_bytes": in_bytes, "kept": len(keep), "kept_bytes": kept_bytes,
             "rej": dict(rej), "rej_bytes": dict(rej_bytes)}
    write_shard(pa.Table.from_pylist(keep, schema=DOC_SCHEMA), Path(dst))
    write_json(stats, Path(dst).with_suffix(".stats.json"))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--no-decontam", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    fc = cfg["filter"]
    raw = data_dir(cfg, "raw", root=args.data_root)
    out = data_dir(cfg, "filtered", root=args.data_root)

    decon = []
    if not args.no_decontam:
        from evals.benchmarks import decontam_texts
        decon = decontam_texts()
        log.info("decontaminating against %d benchmark strings", len(decon))

    jobs = []
    for s in list_shards(raw, "raw_*.parquet"):
        dst = out / s.name.replace("raw_", "filt_")
        if not dst.with_suffix(".stats.json").exists():
            jobs.append((str(s), str(dst)))
    log.info("%d shards to filter", len(jobs))
    if jobs:
        with Pool(min(len(jobs), n_workers(fc.get("workers"))), initializer=_init,
                  initargs=(fc, decon)) as pool:
            for i, r in enumerate(pool.imap_unordered(_process, jobs), 1):
                log.info("[%d/%d] kept %d/%d", i, len(jobs), r["kept"], r["in"])

    total = {"in": 0, "in_bytes": 0, "kept": 0, "kept_bytes": 0}
    rej, rej_bytes = Counter(), Counter()
    for sp in sorted(out.glob("filt_*.stats.json")):
        s = read_json(sp)
        for k in total:
            total[k] += s[k]
        rej.update(s["rej"]); rej_bytes.update(s["rej_bytes"])
    total["rej"] = dict(rej.most_common())
    total["rej_bytes"] = dict(rej_bytes.most_common())
    total["keep_rate_docs"] = total["kept"] / max(1, total["in"])
    total["keep_rate_bytes"] = total["kept_bytes"] / max(1, total["in_bytes"])
    write_json(total, out / "report.json")
    log.info("kept %d / %d docs (%.1f%%), %.3f GB / %.3f GB. rejections: %s",
             total["kept"], total["in"], 100 * total["keep_rate_docs"],
             total["kept_bytes"] / 1e9, total["in_bytes"] / 1e9, total["rej"])


if __name__ == "__main__":
    main()
