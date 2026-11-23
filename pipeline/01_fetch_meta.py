"""Stage 01: pull Stack v2 (dedup) Python metadata and prefilter it before fetching contents.

The Stack v2 parquet files only hold metadata + blob_ids; contents live in Software Heritage S3
(fetched in stage 02). We download parquet files one at a time from the HF Hub, filter them
vectorized with pyarrow, write metadata shards, and stop once ~target_raw_bytes of content is kept.

Requires: HF_TOKEN env var (account must have accepted the Stack v2 terms).

    python -m pipeline.01_fetch_meta [--target-bytes 50_000_000]
"""
from __future__ import annotations

import argparse
import os
import random

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from huggingface_hub import HfApi, hf_hub_download

from pipeline.common import data_dir, get_logger, load_config, read_json, write_json

log = get_logger("fetch_meta")

KEEP_COLS = ["blob_id", "repo_name", "path", "length_bytes", "star_events_count",
             "license_type", "src_encoding"]


def prefilter(t: pa.Table, fc: dict) -> pa.Table:
    cols = set(t.column_names)
    mask = pc.and_(pc.greater_equal(t["length_bytes"], fc["min_bytes"]),
                   pc.less_equal(t["length_bytes"], fc["max_bytes"]))
    for flag in ("is_vendor", "is_generated"):
        if flag in cols:
            mask = pc.and_(mask, pc.invert(pc.fill_null(t[flag], False)))
    if "extension" in cols:
        mask = pc.and_(mask, pc.equal(pc.utf8_lower(t["extension"]), "py"))
    if fc.get("permissive_only") and "license_type" in cols:
        mask = pc.and_(mask, pc.equal(t["license_type"], "permissive"))
    t = t.filter(mask)
    if "star_events_count" not in cols:
        t = t.append_column("star_events_count", pa.array([0] * len(t), pa.int64()))
    return t.select([c for c in KEEP_COLS if c in t.column_names])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--target-bytes", type=int, default=None)
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    fc = cfg["fetch"]
    target = args.target_bytes or fc["target_raw_bytes"]
    out = data_dir(cfg, "meta", root=args.data_root)
    cache = data_dir(cfg, "hf_cache", root=args.data_root)
    state_path = out / "_state.json"
    state = read_json(state_path, {"done_files": [], "kept_bytes": 0, "kept_rows": 0, "shards": 0})

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("Set HF_TOKEN (and accept the terms at hf.co/datasets/bigcode/the-stack-v2-dedup)")

    api = HfApi(token=token)
    files = [f for f in api.list_repo_files(fc["dataset"], repo_type="dataset")
             if f.startswith(fc["data_dir"] + "/") and f.endswith(".parquet")]
    random.Random(cfg["seed"]).shuffle(files)  # spread across the corpus, deterministically
    log.info("%d parquet files under %s", len(files), fc["data_dir"])

    for fname in files:
        # Stop when within one minimum-size doc of the target: the trim below lands just under
        # it, and without the slack every remaining parquet would be downloaded to keep 1 row.
        if state["kept_bytes"] >= target - fc["max_bytes"]:
            break
        if fname in state["done_files"]:
            continue
        local = hf_hub_download(fc["dataset"], fname, repo_type="dataset", token=token,
                                cache_dir=str(cache))
        t = prefilter(pq.read_table(local), fc)
        os.remove(local)  # metadata parquet files are big; we only keep the filtered rows
        # trim the last file so we land close to the target
        remaining = target - state["kept_bytes"]
        csum = pc.cumulative_sum(t["length_bytes"]).to_numpy()
        n = int((csum <= remaining).sum()) if len(csum) else 0
        t = t.slice(0, max(n, 1) if len(t) else 0)
        shard = out / f"meta_{state['shards']:05d}.parquet"
        tmp = shard.with_suffix(".parquet.tmp")
        pq.write_table(t, tmp, compression="zstd")
        os.replace(tmp, shard)  # atomic: 02 may be listing meta shards concurrently
        state["shards"] += 1
        state["kept_rows"] += len(t)
        state["kept_bytes"] += int(pc.sum(t["length_bytes"]).as_py() or 0)
        state["done_files"].append(fname)
        write_json(state, state_path)
        log.info("%s -> %d rows | total %.2f GB / %.2f GB",
                 fname, len(t), state["kept_bytes"] / 1e9, target / 1e9)

    log.info("done: %d rows, %.2f GB in %d shards", state["kept_rows"],
             state["kept_bytes"] / 1e9, state["shards"])


if __name__ == "__main__":
    main()
