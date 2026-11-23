"""Stage 06: train byte-level BPE (vocab 32768) on a sample of the TRAIN split only.

    python -m pipeline.06_train_tokenizer [--data-root data_dry] [--vocab-size 32768]

Writes data/tok/tokenizer.json and data/tok/report.json (roundtrip check + bytes/token on val).
"""
from __future__ import annotations

import argparse

from tokenizers import pre_tokenizers, trainers

from lm.tokenizer import SPECIALS, build_empty, load
from pipeline.common import data_dir, get_logger, list_shards, load_config, read_shard, write_json

log = get_logger("tokenizer")


def iter_split(d, max_bytes: int):
    seen = 0
    for shard in list_shards(d):
        for text in read_shard(shard, ["content"])["content"].to_pylist():
            yield text
            seen += len(text)
            if seen >= max_bytes:
                return


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/data.yaml")
    ap.add_argument("--data-root", default=None)
    ap.add_argument("--vocab-size", type=int, default=None)
    ap.add_argument("--check-docs", type=int, default=1000)
    args = ap.parse_args()

    cfg = load_config(args.config)
    tc = cfg["tokenizer"]
    vocab = args.vocab_size or tc["vocab_size"]
    assert vocab <= 65535, "token arrays are uint16"
    train_dir = data_dir(cfg, "split", "train", root=args.data_root)
    val_dir = data_dir(cfg, "split", "val", root=args.data_root)
    out = data_dir(cfg, "tok", root=args.data_root)

    tok = build_empty()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab, min_frequency=tc["min_frequency"], special_tokens=SPECIALS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    log.info("training BPE vocab=%d on up to %.2f GB of train", vocab, tc["sample_bytes"] / 1e9)
    tok.train_from_iterator(iter_split(train_dir, tc["sample_bytes"]), trainer=trainer)
    path = out / "tokenizer.json"
    tok.save(str(path))
    tok = load(path)  # asserts special-token ids

    # sanity: lossless roundtrip + compression on held-out val
    n_ok = n = n_bytes = n_tok = 0
    for text in iter_split(val_dir, 1 << 62):
        ids = tok.encode(text, add_special_tokens=False).ids
        n_ok += tok.decode(ids, skip_special_tokens=False) == text
        n += 1
        n_bytes += len(text.encode("utf-8", "surrogatepass"))
        n_tok += len(ids)
        if n >= args.check_docs:
            break
    report = {"vocab_size": tok.get_vocab_size(), "val_docs_checked": n,
              "roundtrip_ok": n_ok, "bytes_per_token": n_bytes / max(1, n_tok)}
    write_json(report, out / "report.json")
    log.info("tokenizer: %s", report)
    if n_ok != n:
        log.warning("roundtrip failed on %d docs", n - n_ok)


if __name__ == "__main__":
    main()
