"""Memmapped token arrays + random-window batch sampler (DDP-aware via per-rank seeding)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def open_tokens(path: str | Path) -> np.memmap:
    return np.memmap(path, dtype=np.uint16, mode="r")


def open_index(path: str | Path) -> np.ndarray:
    return np.fromfile(path, dtype=np.int64)


class RandomWindows:
    """Samples B windows of ctx_len+1 tokens uniformly from a flat token array.

    Windows cross document boundaries (docs are EOT-separated); standard GPT pretraining practice.
    State is just the RNG, which is checkpointed for exact resume.
    """

    def __init__(self, path, ctx_len: int, batch: int, seed: int, rank: int = 0):
        self.tokens = open_tokens(path)
        self.ctx, self.batch = ctx_len, batch
        assert len(self.tokens) > ctx_len + 1, f"{path} has only {len(self.tokens)} tokens"
        self.rng = np.random.default_rng([seed, rank])

    def next(self, device) -> tuple[torch.Tensor, torch.Tensor]:
        starts = self.rng.integers(0, len(self.tokens) - self.ctx - 1, size=self.batch)
        buf = np.stack([self.tokens[s:s + self.ctx + 1] for s in starts]).astype(np.int64)
        t = torch.from_numpy(buf)
        if device.type == "cuda":
            t = t.pin_memory().to(device, non_blocking=True)
        else:
            t = t.to(device)
        return t[:, :-1], t[:, 1:]

    def state(self):
        return self.rng.bit_generator.state

    def load_state(self, s):
        self.rng.bit_generator.state = s


def sequential_windows(path, ctx_len: int, batch: int, max_batches: int | None = None):
    """Deterministic non-overlapping windows from the start of the array (for evaluation)."""
    tokens = open_tokens(path)
    n = (len(tokens) - 1) // ctx_len
    if max_batches is not None:
        n = min(n, max_batches * batch)
    for b in range(0, n, batch):
        rows = [tokens[i * ctx_len:i * ctx_len + ctx_len + 1] for i in range(b, min(b + batch, n))]
        buf = torch.from_numpy(np.stack(rows).astype(np.int64))
        yield buf[:, :-1], buf[:, 1:]
