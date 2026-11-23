"""MinHash signatures + LSH banding + union-find, numpy-only.

Hash family: multiply-shift on 32-bit shingle hashes, h_i(x) = ((a_i * x + b_i) mod 2^64) >> 32,
with random odd a_i. Signature entry i = min over shingles of h_i (uint32).
"""
from __future__ import annotations

import re

import numpy as np
import xxhash

_TOKEN = re.compile(r"\w+|[^\w\s]")
_WS = re.compile(r"\s+")


def normalize_ws(text: str) -> str:
    return _WS.sub(" ", text).strip()


def exact_hash(text: str) -> int:
    return xxhash.xxh64_intdigest(normalize_ws(text).encode("utf-8", "surrogatepass"))


def perm_params(num_perm: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.integers(1, 2**63, size=num_perm, dtype=np.uint64) | np.uint64(1)
    b = rng.integers(0, 2**63, size=num_perm, dtype=np.uint64)
    return a, b


def shingle_hashes(text: str, k: int) -> np.ndarray:
    toks = _TOKEN.findall(text)
    if len(toks) < k:
        toks = toks + [""] * (k - len(toks))
    sh = {xxhash.xxh32_intdigest(" ".join(toks[i:i + k]).encode("utf-8", "surrogatepass")) for i in range(len(toks) - k + 1)}
    return np.fromiter(sh, dtype=np.uint64, count=len(sh))


def signature(text: str, k: int, a: np.ndarray, b: np.ndarray, chunk: int = 4096) -> np.ndarray:
    x = shingle_hashes(text, k)
    sig = np.full(a.shape[0], np.iinfo(np.uint32).max, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for s in range(0, len(x), chunk):  # bound memory on big files
            h = (x[s:s + chunk, None] * a[None, :] + b[None, :]) >> np.uint64(32)
            np.minimum(sig, h.min(axis=0), out=sig)
    return sig.astype(np.uint32)


def jaccard_estimate(s1: np.ndarray, s2: np.ndarray) -> float:
    return float((s1 == s2).mean())


def band_keys(sigs: np.ndarray, bands: int, rows: int) -> np.ndarray:
    """(N, P) uint32 -> (bands, N) uint64 keys, one hashed key per band."""
    n, p = sigs.shape
    assert bands * rows == p, "bands*rows must equal num_perm"
    mult = np.random.default_rng(0).integers(1, 2**63, size=rows, dtype=np.uint64) | np.uint64(1)
    keys = np.empty((bands, n), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for bi in range(bands):
            blk = sigs[:, bi * rows:(bi + 1) * rows].astype(np.uint64)
            k = np.zeros(n, dtype=np.uint64)
            for r in range(rows):
                k = (k ^ blk[:, r]) * mult[r]
                k ^= k >> np.uint64(29)
            keys[bi] = k
    return keys


class UnionFind:
    def __init__(self, n: int):
        self.parent = np.arange(n, dtype=np.int64)

    def find(self, x: int) -> int:
        p = self.parent
        root = x
        while p[root] != root:
            root = p[root]
        while p[x] != root:
            p[x], x = root, p[x]
        return int(root)

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            if rx < ry:
                rx, ry = ry, rx
            self.parent[rx] = ry

    def union_groups(self, keys: np.ndarray) -> int:
        """Union every set of indices sharing an equal key. Returns number of unions attempted."""
        order = np.argsort(keys, kind="stable")
        sk = keys[order]
        same = np.flatnonzero(sk[1:] == sk[:-1])  # order[i] and order[i+1] share a key
        for i in same:
            self.union(int(order[i]), int(order[i + 1]))
        return len(same)

    def roots(self) -> np.ndarray:
        return np.array([self.find(i) for i in range(len(self.parent))], dtype=np.int64)
