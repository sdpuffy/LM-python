import json

import numpy as np
import torch

from lm.data import RandomWindows, open_index, open_tokens, sequential_windows

CPU = torch.device("cpu")


def _bin(tmp_path, n=1000):
    p = tmp_path / "x.bin"
    np.arange(n, dtype=np.uint16).tofile(p)
    return p


def test_random_windows_bounds_and_shift(tmp_path):
    rw = RandomWindows(_bin(tmp_path), ctx_len=32, batch=16, seed=0)
    for _ in range(50):
        x, y = rw.next(CPU)
        assert x.shape == y.shape == (16, 32)
        assert (y - x == 1).all()  # arange data => target is input shifted by one
        assert x.min() >= 0 and y.max() <= 999


def test_random_windows_resume(tmp_path):
    p = _bin(tmp_path)
    a = RandomWindows(p, 32, 4, seed=3)
    a.next(CPU)
    st = a.state()
    want = a.next(CPU)[0]
    b = RandomWindows(p, 32, 4, seed=99)
    b.load_state(st)
    assert torch.equal(b.next(CPU)[0], want)


def test_ranks_differ(tmp_path):
    p = _bin(tmp_path)
    a = RandomWindows(p, 32, 4, seed=3, rank=0).next(CPU)[0]
    b = RandomWindows(p, 32, 4, seed=3, rank=1).next(CPU)[0]
    assert not torch.equal(a, b)


def test_sequential_windows(tmp_path):
    p = _bin(tmp_path, 1000)
    batches = list(sequential_windows(p, 100, 4))
    assert sum(len(x) for x, _ in batches) == 9  # (1000-1)//100
    assert batches[0][0][1, 0].item() == 100
    assert len(list(sequential_windows(p, 100, 4, max_batches=1))) == 1


def test_dry_run_bins_consistent(dry_bin):
    meta = json.loads((dry_bin / "meta.json").read_text())
    for split in ("train", "val", "test"):
        for suffix, key in (("", "tokens"), ("_fim", "tokens_fim")):
            toks = open_tokens(dry_bin / f"{split}{suffix}.bin")
            idx = open_index(dry_bin / f"{split}{suffix}.idx")
            assert idx[0] == 0 and idx[-1] == len(toks) == meta["splits"][split][key]
            assert len(idx) == meta["splits"][split]["docs"] + 1
            assert (np.diff(idx) > 0).all()
            assert (toks[idx[1:] - 1] == 0).all()  # every doc ends with EOT
            assert toks.max() < meta["vocab_size"]
