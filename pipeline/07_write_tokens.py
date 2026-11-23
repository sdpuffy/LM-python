"""Stage 07: tokenize each split into flat uint16 arrays + int64 doc-offset indexes.

    python -m pipeline.07_write_tokens [--data-root data_dry] [--no-fim]

Outputs in data/bin/:
  {split}.bin / {split}.idx          plain docs, each followed by <|endoftext|>
  {split}_fim.bin / {split}_fim.idx  same docs, fim_rate of them FIM-transformed (fixed seed)
  meta.json                          token counts, vocab, special ids, FIM params
  tokenizer.json                     copy of the tokenizer used
.idx holds the start offset of every doc plus a final entry == total tokens.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil

import numpy as np

from lm import fim
from lm.tokenizer import SPECIALS, load
from pipeline.common import data_dir, get_logger, list_shards, load_config, read_shard, write_json

log = get_logger("write_tokens")
SPLITS = ("train", "val", "test")


class TokenWriter:
    def __init__(self, path_bin, path_idx):
        self.path_bin, self.path_idx = path_bin, path_idx
        self.tmp_bin = open(str(path_bin) + ".tmp", "wb")
        self.offsets = [0]

    def add(self, docs: list[list[int]]):
        if not docs:
            return
        arr = np.fromiter((t for d in docs for t in d), dtype=np.uint16)
        arr.tofile(self.tmp_bin)
        for d in docs:
            self.offsets.append(self.offsets[-1] + len(d))

    def close(self) -> int:
        self.tmp_bin.close()
        np.asarray(self.offsets, dtype=np.int64).tofile(str(self.path_idx) + ".tmp")
        shutil.move(str(self.path_bin) + ".tmp", self.path_bin)
        shutil.move(str(self.path_idx) + ".tmp", self.path_idx)
        return self.offsets[-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--no-fim", action="store_true")
    ap.add_argument("--batch-docs", type=int, default=2000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    kc = cfg["tokens"]
    tok_path = data_dir(cfg, "tok", root=args.data_root) / "tokenizer.json"
    tok = load(tok_path)
    assert tok.get_vocab_size() <= 65535
    out = data_dir(cfg, "bin", root=args.data_root)
    shutil.copy(tok_path, out / "tokenizer.json")

    meta = {"vocab_size": tok.get_vocab_size(), "dtype": "uint16",
            "special_tokens": {s: i for i, s in enumerate(SPECIALS)},
            "fim_rate": kc["fim_rate"], "fim_spm_rate": kc["fim_spm_rate"], "seed": cfg["seed"],
            "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(), "splits": {}}
    for si, split in enumerate(SPLITS):
        shards = list_shards(data_dir(cfg, "split", split, root=args.data_root))
        plain = TokenWriter(out / f"{split}.bin", out / f"{split}.idx")
        fimw = None if args.no_fim else TokenWriter(out / f"{split}_fim.bin", out / f"{split}_fim.idx")
        n_docs = n_bytes = 0
        for shi, shard in enumerate(shards):
            texts = read_shard(shard, ["content"])["content"].to_pylist()
            rng = np.random.default_rng([cfg["seed"], si, shi])
            for b in range(0, len(texts), args.batch_docs):
                batch = texts[b:b + args.batch_docs]
                plain.add(fim.encode_docs(tok, batch))
                if fimw:
                    fimw.add(fim.encode_docs(tok, batch, rng, kc["fim_rate"], kc["fim_spm_rate"]))
                n_docs += len(batch)
                n_bytes += sum(len(t.encode("utf-8", "surrogatepass")) for t in batch)
            log.info("%s shard %d/%d: %d docs, %d tokens so far", split, shi + 1, len(shards),
                     n_docs, plain.offsets[-1])
        info = {"docs": n_docs, "bytes": n_bytes, "tokens": plain.close()}
        if fimw:
            info["tokens_fim"] = fimw.close()
        info["bytes_per_token"] = n_bytes / max(1, info["tokens"] - n_docs)  # exclude EOTs
        meta["splits"][split] = info
        log.info("%s: %s", split, info)
    write_json(meta, out / "meta.json")


if __name__ == "__main__":
    main()
