"""Shared helpers for the data pipeline: config, paths, parquet shard IO, logging."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Iterator

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

ROOT = Path(__file__).resolve().parent.parent

# Columns carried through every stage after content fetch.
DOC_SCHEMA = pa.schema([
    ("blob_id", pa.string()),
    ("repo_name", pa.string()),
    ("path", pa.string()),
    ("stars", pa.int64()),
    ("license_type", pa.string()),
    ("content", pa.large_string()),
])


def load_config(path: str | os.PathLike = "configs/data.yaml") -> dict:
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with open(p, encoding="utf-8") as f:
        return yaml.safe_load(f)


def data_dir(cfg: dict, *parts: str, root: str | None = None) -> Path:
    base = Path(root or cfg.get("data_root", "data"))
    if not base.is_absolute():
        base = ROOT / base
    d = base.joinpath(*parts)
    d.mkdir(parents=True, exist_ok=True)
    return d


def get_logger(name: str) -> logging.Logger:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    return logging.getLogger(name)


def n_workers(requested: int | None) -> int:
    return requested if requested and requested > 0 else max(1, (os.cpu_count() or 2) - 1)


def list_shards(d: Path, pattern: str = "*.parquet") -> list[Path]:
    return sorted(p for p in Path(d).glob(pattern) if not p.name.startswith("_"))


def write_shard(rows: list[dict] | pa.Table, path: Path, schema: pa.Schema = DOC_SCHEMA) -> None:
    """Atomic write: write to tmp then rename, so a killed run never leaves a half shard."""
    table = rows if isinstance(rows, pa.Table) else pa.Table.from_pylist(rows, schema=schema)
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(table, tmp, compression="zstd")
    os.replace(tmp, path)


def read_shard(path: Path, columns: list[str] | None = None) -> pa.Table:
    return pq.read_table(path, columns=columns)


def iter_docs(d: Path, columns: list[str] | None = None) -> Iterator[dict]:
    for shard in list_shards(d):
        yield from read_shard(shard, columns).to_pylist()


def write_json(obj, path: Path) -> None:
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)
    os.replace(tmp, path)


def read_json(path: Path, default=None):
    if not Path(path).exists():
        return default
    with open(path, encoding="utf-8") as f:
        return json.load(f)
