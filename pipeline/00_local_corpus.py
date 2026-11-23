"""Stage 00 (dry-run only): build a small raw corpus from local .py files, no credentials needed.

Produces raw shards in the same schema as stage 02 so stages 03-07 can be exercised end to end.
"Repos" are top-level packages (e.g. site-packages/numpy -> repo "local/numpy").

    python -m pipeline.00_local_corpus --data-root data_dry --max-bytes 50_000_000
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import sysconfig
from pathlib import Path

from pipeline.common import data_dir, get_logger, load_config, write_shard

log = get_logger("local_corpus")


def default_roots() -> list[Path]:
    paths = sysconfig.get_paths()
    return [Path(paths["stdlib"]), Path(paths["purelib"])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--data-root", default="data_dry")
    ap.add_argument("--max-bytes", type=int, default=50_000_000)
    ap.add_argument("--roots", nargs="*", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    raw_dir = data_dir(cfg, "raw", root=args.data_root)
    roots = [Path(r) for r in args.roots] if args.roots else default_roots()

    docs, total, shard = [], 0, 0
    for root in roots:
        for p in sorted(root.rglob("*.py")):
            try:
                text = p.read_text(encoding="utf-8")
            except (UnicodeDecodeError, OSError):
                continue
            rel = p.relative_to(root)
            repo = f"local/{root.name}/{rel.parts[0] if len(rel.parts) > 1 else rel.stem}"
            docs.append({
                "blob_id": hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest(),
                "repo_name": repo, "path": str(rel).replace("\\", "/"), "stars": 0,
                "license_type": "permissive", "content": text,
            })
            total += len(text.encode("utf-8", "surrogatepass"))
            if len(docs) >= 20_000:
                write_shard(docs, raw_dir / f"raw_{shard:05d}.parquet"); shard += 1; docs = []
            if total >= args.max_bytes:
                break
        if total >= args.max_bytes:
            break
    if docs:
        write_shard(docs, raw_dir / f"raw_{shard:05d}.parquet"); shard += 1
    log.info("wrote %d shards, %.1f MB from %s (python %s)", shard, total / 1e6,
             [str(r) for r in roots], sys.version.split()[0])


if __name__ == "__main__":
    main()
