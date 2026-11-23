"""Stage 02: fetch file contents for each metadata row from Software Heritage S3.

Contents are gzip blobs at s3://softwareheritage/content/{blob_id}. Uses anonymous (unsigned)
requests by default (`fetch.s3_unsigned`); AWS credentials are only needed if that is off.
Resumable: a raw shard is written per meta shard; existing raw shards are skipped.

    python -m pipeline.02_fetch_content [--workers 64]
"""
from __future__ import annotations

import argparse
import codecs
import gzip
from concurrent.futures import ThreadPoolExecutor

import boto3
import pyarrow.parquet as pq
from botocore import UNSIGNED
from botocore.config import Config
from tqdm import tqdm

from pipeline.common import data_dir, get_logger, list_shards, load_config, read_json, write_shard

log = get_logger("fetch_content")


def make_fetcher(bucket: str, workers: int, unsigned: bool = True):
    # The softwareheritage bucket is public-read; anonymous GETs work even when an IAM user's
    # policy denies S3 (signed requests then fail with AccessDenied).
    extra = {"signature_version": UNSIGNED} if unsigned else {}
    s3 = boto3.session.Session().client(
        "s3", region_name="us-east-1",
        config=Config(max_pool_connections=workers, retries={"max_attempts": 8, "mode": "adaptive"},
                      **extra))

    def fetch(row: dict) -> dict | None:
        try:
            obj = s3.get_object(Bucket=bucket, Key=f"content/{row['blob_id']}")
            raw = gzip.decompress(obj["Body"].read())
        except Exception as e:  # noqa: BLE001 - missing blobs are dropped, not fatal
            return {"_err": type(e).__name__}
        enc = row.get("src_encoding") or "utf-8"
        try:
            codecs.lookup(enc)
        except LookupError:
            enc = "utf-8"
        try:
            text = raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            return {"_err": "decode"}
        return {
            "blob_id": row["blob_id"],
            "repo_name": row["repo_name"],
            "path": row["path"],
            "stars": int(row.get("star_events_count") or 0),
            "license_type": row.get("license_type") or "",
            "content": text,
        }

    return fetch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    fc = cfg["fetch"]
    workers = args.workers or fc["s3_workers"]
    max_err_frac = fc.get("max_err_frac", 0.2)
    meta_dir = data_dir(cfg, "meta", root=args.data_root)
    raw_dir = data_dir(cfg, "raw", root=args.data_root)
    fetch = make_fetcher(fc["s3_bucket"], workers, fc.get("s3_unsigned", True))

    shards = list_shards(meta_dir, "meta_*.parquet")
    # Only take meta shards that 01 has finished (recorded in _state.json), so 02 can run while
    # 01 is still downloading without picking up a half-written shard.
    state = read_json(meta_dir / "_state.json", None)
    if state is not None:
        shards = [s for s in shards if int(s.stem.split("_")[1]) < state["shards"]]
    log.info("%d meta shards ready", len(shards))
    chunk = fc.get("shard_rows", 100_000)
    with ThreadPoolExecutor(workers) as pool:
        for shard in shards:
            table = pq.read_table(shard)
            # One raw shard per `chunk` meta rows: bounded memory (a meta shard can hold ~8 GB of
            # content) and resume granularity of one chunk instead of one whole meta shard.
            for ci, start in enumerate(range(0, len(table), chunk)):
                out = raw_dir / f"{shard.stem.replace('meta_', 'raw_')}_{ci:04d}.parquet"
                if out.exists():
                    continue
                fetch_chunk(pool, fetch, table.slice(start, chunk).to_pylist(), out, max_err_frac)


def fetch_chunk(pool, fetch, rows: list[dict], out, max_err_frac: float) -> None:
    docs, errs = [], {}
    for r in tqdm(pool.map(fetch, rows), total=len(rows), desc=out.name, mininterval=5):
        if r is None or "_err" in r:
            k = (r or {}).get("_err", "none")
            errs[k] = errs.get(k, 0) + 1
        else:
            docs.append(r)
    # Don't write (and thereby mark as done) a shard where most fetches failed: that means
    # auth/throttling trouble, not missing blobs. Resume would otherwise skip it forever.
    n_err = sum(v for k, v in errs.items() if k != "decode")
    if rows and n_err > max_err_frac * len(rows):
        raise SystemExit(f"{out.name}: {n_err}/{len(rows)} fetches failed {errs}; "
                         "not writing shard (check S3 access / throttling)")
    write_shard(docs, out)
    log.info("%s: %d docs, errors %s", out.name, len(docs), errs)


if __name__ == "__main__":
    main()
