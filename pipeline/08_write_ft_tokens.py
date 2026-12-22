"""Stage 08: line-aligned FIM token data for training on top of the 125M run.

    python -m pipeline.08_write_ft_tokens [--section ft_tokens|cont_tokens] [--data-root data_dry]
                                          [--train-tokens N] [--val-tokens N]

A section of configs/data.yaml picks the output dir (`out`), the file tag (`name`) and the FIM settings:
  ft_tokens   -> data/bin_ft:   the FIM fine-tune (last train shards, 300M tokens)
  cont_tokens -> data/bin_cont: continued pretraining (every train shard; train_tokens 0 = all)
Outputs (NAME = the section's name):
  train_NAME.bin / .idx  train shards (from the end) until train_tokens, FIM'd with the section's span
  val_NAME.bin / .idx    first val docs until val_tokens, same transform (tracks the FIM skill)
  val_plain.bin / .idx   the same val docs, plain (tracks forgetting of left-to-right LM)
  meta.json, tokenizer.json
Seeds differ from stage 07 and between sections, so FIM cuts differ from pretraining.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import shutil

import numpy as np

from lm import fim
from lm.tokenizer import SPECIALS, load
from pipeline.common import data_dir, get_logger, list_shards, load_config, read_shard, write_json

TokenWriter = importlib.import_module("pipeline.07_write_tokens").TokenWriter
log = get_logger("write_ft_tokens")
STAGE = 8  # mixed into the RNG seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--section", default="ft_tokens", choices=["ft_tokens", "cont_tokens"])
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--train-tokens", type=int, default=None)
    ap.add_argument("--val-tokens", type=int, default=None)
    ap.add_argument("--batch-docs", type=int, default=2000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    fc = cfg[args.section]
    name, sec_seed = fc.get("name", "ft"), [] if args.section == "ft_tokens" else [1]  # ft keeps its old seeds
    budget = {"train": args.train_tokens or fc["train_tokens"] or float("inf"),
              "val": args.val_tokens or fc["val_tokens"]}
    tok_path = data_dir(cfg, "tok", root=args.data_root) / "tokenizer.json"
    tok = load(tok_path)
    out = data_dir(cfg, fc.get("out", "bin_ft"), root=args.data_root)
    shutil.copy(tok_path, out / "tokenizer.json")
    meta = {"vocab_size": tok.get_vocab_size(), "dtype": "uint16",
            "special_tokens": {s: i for i, s in enumerate(SPECIALS)},
            "fim_rate": fc["fim_rate"], "fim_spm_rate": fc["fim_spm_rate"], "span": fc["span"],
            "line_frac": fim.LINE_FRAC, "max_block_lines": fim.MAX_BLOCK_LINES, "seed": [cfg["seed"], STAGE, *sec_seed], "section": args.section, "name": name,
            "tokenizer_sha256": hashlib.sha256(tok_path.read_bytes()).hexdigest(), "splits": {}}

    for split in ("train", "val"):
        shards = list_shards(data_dir(cfg, "split", split, root=args.data_root))
        if split == "train":
            shards = shards[::-1]  # take from the end
        ftw = TokenWriter(out / f"{split}_{name}.bin", out / f"{split}_{name}.idx")
        plain = TokenWriter(out / "val_plain.bin", out / "val_plain.idx") if split == "val" else None
        rng = np.random.default_rng([cfg["seed"], STAGE, *sec_seed, 0 if split == "train" else 1])
        n_docs, used = 0, []
        for shard in shards:
            texts = read_shard(shard, ["content"])["content"].to_pylist()
            used.append(shard.name)
            for b in range(0, len(texts), args.batch_docs):
                batch = texts[b:b + args.batch_docs]
                ftw.add(fim.encode_docs(tok, batch, rng, fc["fim_rate"], fc["fim_spm_rate"], fc["span"]))
                if plain:
                    plain.add(fim.encode_docs(tok, batch))
                n_docs += len(batch)
                if ftw.offsets[-1] >= budget[split]:
                    break
            log.info("%s %s: %d docs, %d tokens so far", split, shard.name, n_docs, ftw.offsets[-1])
            if ftw.offsets[-1] >= budget[split]:
                break
        info = {"docs": n_docs, "shards": used, "tokens_ft": ftw.close()}
        if plain:
            info["tokens_plain"] = plain.close()
        meta["splits"][split] = info
        log.info("%s: %s", split, info)
    write_json(meta, out / "meta.json")


if __name__ == "__main__":
    main()
