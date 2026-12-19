"""Fill-in-the-middle transform (SantaCoder/StarCoder style), character-level split points.

PSM: <fim_prefix> prefix <fim_suffix> suffix <fim_middle> middle
SPM: <fim_prefix> <fim_suffix> suffix <fim_middle> prefix middle   (StarCoder's SPM variant)
The document's trailing <|endoftext|> is appended by the caller in both cases.

Span choice (`span`): "char" (pretraining default) cuts at two random character positions; "lines" cuts
only at line boundaries, with a short middle of whole lines (1 line half the time, else 2..15), so the
model learns to end a short infill with <|endoftext|>; "mix" picks "lines" with probability
LINE_FRAC per FIM doc, else "char".
"""
from __future__ import annotations

import numpy as np

from lm.tokenizer import EOT_ID, FIM_MIDDLE_ID, FIM_PREFIX_ID, FIM_SUFFIX_ID


def split_points(text: str, rng: np.random.Generator) -> tuple[str, str, str]:
    a, b = sorted(rng.integers(0, len(text) + 1, size=2).tolist())
    return text[:a], text[a:b], text[b:]


LINE_FRAC = 0.7     # "mix": share of FIM docs cut at line boundaries
MAX_BLOCK_LINES = 15


def split_points_lines(text: str, rng: np.random.Generator) -> tuple[str, str, str]:
    """Cut at line boundaries: prefix is empty or ends with a newline, middle is 1..15 whole lines
    starting at a non-blank line. Falls back to split_points() for a text with no non-blank line.
    """
    lines = text.split("\n")
    lines = [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines[-1] else [])
    starts = [i for i, ln in enumerate(lines) if ln.strip()]
    if not starts:
        return split_points(text, rng)
    n = len(lines)
    k = 1 if rng.random() < 0.5 or n < 2 else int(rng.integers(2, min(MAX_BLOCK_LINES, n) + 1))
    ok = [i for i in starts if i + k <= n] or starts
    a = ok[int(rng.integers(0, len(ok)))]
    k = min(k, n - a)
    return "".join(lines[:a]), "".join(lines[a:a + k]), "".join(lines[a + k:])


def plan(texts: list[str], rng: np.random.Generator, fim_rate: float, spm_rate: float, span: str = "char"):
    """Decide per doc: None (plain) or (mode, prefix, middle, suffix).

    span="char" draws exactly as before (existing .bin files stay reproducible).
    """
    assert span in ("char", "lines", "mix"), span
    out = []
    for t in texts:
        if rng.random() < fim_rate:
            mode = "spm" if rng.random() < spm_rate else "psm"
            lines = span == "lines" or (span == "mix" and rng.random() < LINE_FRAC)
            out.append((mode, *(split_points_lines(t, rng) if lines else split_points(t, rng))))
        else:
            out.append(None)
    return out


def assemble(mode: str, pre: list[int], mid: list[int], suf: list[int]) -> list[int]:
    if mode == "psm":
        return [FIM_PREFIX_ID, *pre, FIM_SUFFIX_ID, *suf, FIM_MIDDLE_ID, *mid]
    if mode == "spm":
        return [FIM_PREFIX_ID, FIM_SUFFIX_ID, *suf, FIM_MIDDLE_ID, *pre, *mid]
    raise ValueError(mode)


def encode_docs(tok, texts: list[str], rng: np.random.Generator | None = None,
                fim_rate: float = 0.0, spm_rate: float = 0.5, span: str = "char") -> list[list[int]]:
    """Encode docs (each followed by EOT), FIM-transforming a fim_rate fraction of them."""
    if rng is None or fim_rate <= 0:
        encs = tok.encode_batch(texts, add_special_tokens=False)
        return [e.ids + [EOT_ID] for e in encs]
    plans = plan(texts, rng, fim_rate, spm_rate, span)
    flat = []
    for t, p in zip(texts, plans):
        flat.extend([t] if p is None else [p[1], p[2], p[3]])
    encs = iter(tok.encode_batch(flat, add_special_tokens=False))
    docs = []
    for p in plans:
        if p is None:
            docs.append(next(encs).ids + [EOT_ID])
        else:
            pre, mid, suf = next(encs).ids, next(encs).ids, next(encs).ids
            docs.append(assemble(p[0], pre, mid, suf) + [EOT_ID])
    return docs


def invert(ids: list[int]) -> tuple[str, list[int], list[int], list[int]]:
    """Inverse of assemble() for a FIM doc (no trailing EOT): returns (mode, pre, mid, suf).

    In SPM, prefix and middle are concatenated after <fim_middle>, so pre is returned empty and
    mid holds prefix+middle; reconstruct original as decode(mid) + decode(suf).
    """
    assert ids[0] == FIM_PREFIX_ID
    if ids[1] == FIM_SUFFIX_ID:  # SPM
        m = ids.index(FIM_MIDDLE_ID)
        return "spm", [], ids[m + 1:], ids[2:m]
    s = ids.index(FIM_SUFFIX_ID)
    m = ids.index(FIM_MIDDLE_ID)
    return "psm", ids[1:s], ids[m + 1:], ids[s + 1:m]
