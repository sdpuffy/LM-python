"""Stage 02: fetch file contents for each metadata row from Software Heritage S3.

Contents are gzip blobs at s3://softwareheritage/content/{blob_id}. Requires AWS credentials
(any free AWS account; standard boto3 env vars / ~/.aws/credentials).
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
from botocore.config import Config
from tqdm import tqdm

from pipeline.common import data_dir, get_logger, list_shards, load_config, write_shard

log = get_logger("fetch_content")


def make_fetcher(bucket: str, workers: int):
    s3 = boto3.session.Session().client(
        "s3", config=Config(max_pool_connections=workers, retries={"max_attempts": 8, "mode": "adaptive"}))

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
    meta_dir = data_dir(cfg, "meta", root=args.data_root)
    raw_dir = data_dir(cfg, "raw", root=args.data_root)
    fetch = make_fetcher(fc["s3_bucket"], workers)

    shards = list_shards(meta_dir, "meta_*.parquet")
    log.info("%d meta shards", len(shards))
    with ThreadPoolExecutor(workers) as pool:
        for shard in shards:
            out = raw_dir / shard.name.replace("meta_", "raw_")
            if out.exists():
                continue
            rows = pq.read_table(shard).to_pylist()
            docs, errs = [], {}
            for r in tqdm(pool.map(fetch, rows), total=len(rows), desc=shard.name, mininterval=5):
                if r is None or "_err" in r:
                    k = (r or {}).get("_err", "none")
                    errs[k] = errs.get(k, 0) + 1
                else:
                    docs.append(r)
            write_shard(docs, out)
            log.info("%s: %d docs, errors %s", out.name, len(docs), errs)


if __name__ == "__main__":
    main()
