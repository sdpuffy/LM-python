"""Stage 04: exact + MinHash-LSH near-dedup over the whole filtered corpus (before splitting).

    python -m pipeline.04_dedup [--data-root data_dry]

1. Per shard (multiprocess): exact hash of whitespace-normalized content + MinHash signature.
   Cached to data/dedup/_sigs/ so reruns skip this.
2. Union docs sharing an exact hash or any LSH band key (bands x rows ~ 0.7 Jaccard).
3. Keep one doc per cluster: most stars, then shortest path, then first seen.
"""
from __future__ import annotations

import argparse
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc

from pipeline import minhash
from pipeline.common import (data_dir, get_logger, list_shards, load_config, n_workers,
                             read_shard, write_json, write_shard)

log = get_logger("dedup")
_P: dict = {}


def _init(dc: dict, seed: int):
    a, b = minhash.perm_params(dc["num_perm"], seed)
    _P.update(dc=dc, a=a, b=b)


def _sig_shard(job: tuple[str, str]) -> str:
    src, dst = job
    t = read_shard(Path(src), ["content", "stars", "path"])
    texts = t["content"].to_pylist()
    sigs = np.stack([minhash.signature(x, _P["dc"]["shingle"], _P["a"], _P["b"]) for x in texts]) \
        if texts else np.zeros((0, _P["dc"]["num_perm"]), np.uint32)
    exact = np.array([minhash.exact_hash(x) for x in texts], dtype=np.uint64)
    stars = np.asarray(t["stars"].to_numpy(zero_copy_only=False), dtype=np.int64)
    plen = np.array([len(p) for p in t["path"].to_pylist()], dtype=np.int64)
    tmp = dst + ".tmp.npz"
    np.savez(tmp, sigs=sigs, exact=exact, stars=stars, plen=plen)
    Path(tmp).replace(dst)
    return dst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()

    cfg = load_config(args.config)
    dc = cfg["dedup"]
    src_dir = data_dir(cfg, "filtered", root=args.data_root)
    out = data_dir(cfg, "dedup", root=args.data_root)
    sig_dir = data_dir(cfg, "dedup", "_sigs", root=args.data_root)
    shards = list_shards(src_dir, "filt_*.parquet")

    jobs = [(str(s), str(sig_dir / (s.stem + ".npz"))) for s in shards]
    todo = [j for j in jobs if not Path(j[1]).exists()]
    log.info("signatures: %d/%d shards to compute", len(todo), len(jobs))
    if todo:
        with Pool(min(len(todo), n_workers(dc.get("workers"))), initializer=_init, initargs=(dc, cfg["seed"])) as pool:
            for i, _ in enumerate(pool.imap_unordered(_sig_shard, todo), 1):
                log.info("[%d/%d] signatures done", i, len(todo))

    parts = [np.load(j[1]) for j in jobs]
    counts = [len(p["exact"]) for p in parts]
    sigs = np.concatenate([p["sigs"] for p in parts]) if parts else np.zeros((0, dc["num_perm"]), np.uint32)
    exact = np.concatenate([p["exact"] for p in parts])
    stars = np.concatenate([p["stars"] for p in parts])
    plen = np.concatenate([p["plen"] for p in parts])
    n = len(exact)
    log.info("%d docs loaded (signatures %.2f GB)", n, sigs.nbytes / 1e9)

    uf = minhash.UnionFind(n)
    uf.union_groups(exact)
    n_exact_clusters = len(np.unique(uf.roots()))
    for bi, keys in enumerate(minhash.band_keys(sigs, dc["bands"], dc["rows"])):
        uf.union_groups(keys)
    roots = uf.roots()

    # pick representative per cluster: max stars, then min path length, then min index
    idx = np.arange(n)
    order = np.lexsort((idx, plen, -stars, roots))  # last key is primary
    first = np.ones(n, dtype=bool)
    first[1:] = roots[order][1:] != roots[order][:-1]
    keep = np.zeros(n, dtype=bool)
    keep[order[first]] = True

    off = 0
    kept_docs = kept_bytes = 0
    for shard, c in zip(shards, counts):
        m = keep[off:off + c]; off += c
        t = read_shard(shard).filter(pa.array(m))
        kept_docs += len(t)
        kept_bytes += int(pc.sum(pc.binary_length(pc.cast(t["content"], pa.large_binary()))).as_py() or 0)
        write_shard(t, out / shard.name.replace("filt_", "dedup_"))

    report = {"in_docs": n, "after_exact": n_exact_clusters, "exact_removed": n - n_exact_clusters,
              "after_near": int(keep.sum()), "near_removed": n_exact_clusters - int(keep.sum()),
              "kept_bytes": kept_bytes, "removed_frac": 1 - int(keep.sum()) / max(1, n)}
    write_json(report, out / "report.json")
    log.info("dedup: %s", report)


if __name__ == "__main__":
    main()
