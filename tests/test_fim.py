import numpy as np
import pytest

from lm import fim
from lm.tokenizer import EOT_ID, FIM_MIDDLE_ID, FIM_PREFIX_ID, FIM_SUFFIX_ID, load


def test_split_points_cover_text():
    rng = np.random.default_rng(0)
    t = "def f(x):\n    return x + 1\n"
    for _ in range(100):
        a, b, c = fim.split_points(t, rng)
        assert a + b + c == t


@pytest.mark.parametrize("mode", ["psm", "spm"])
def test_assemble_invert_roundtrip(mode):
    pre, mid, suf = [10, 11], [20, 21, 22], [30]
    ids = fim.assemble(mode, pre, mid, suf)
    assert ids[0] == FIM_PREFIX_ID and FIM_SUFFIX_ID in ids and FIM_MIDDLE_ID in ids
    m, p2, m2, s2 = fim.invert(ids)
    assert m == mode and s2 == suf
    assert p2 + m2 == pre + mid


def test_encode_docs_with_real_tokenizer(dry_bin):
    tok = load(dry_bin / "tokenizer.json")
    texts = ["import os\n\nprint(os.getcwd())\n", "def add(a, b):\n    return a + b\n"] * 20
    plain = fim.encode_docs(tok, texts)
    assert all(d[-1] == EOT_ID and EOT_ID not in d[:-1] for d in plain)
    d1 = fim.encode_docs(tok, texts, np.random.default_rng(7), 0.5, 0.5)
    d2 = fim.encode_docs(tok, texts, np.random.default_rng(7), 0.5, 0.5)
    assert d1 == d2  # deterministic under a fixed seed
    n_fim = 0
    for t, d in zip(texts, d1):
        assert d[-1] == EOT_ID
        if d[0] == FIM_PREFIX_ID:
            n_fim += 1
            _, pre, mid, suf = fim.invert(d[:-1])
            assert tok.decode(pre) + tok.decode(mid) + tok.decode(suf) == t
        else:
            assert tok.decode(d[:-1]) == t
    assert 5 < n_fim < 35


LINE_DOCS = [
    "import os\n\n\ndef f(x):\n    y = x + 1\n    return y\n",
    "x = 1",                                   # one line, no trailing newline
    "a = 1\nb = 2",                            # no trailing newline
    "\n\n\n    \nz = 3\n\n\n",                # mostly blank
    "".join(f"v{i} = {i}\n" for i in range(40)),
]


@pytest.mark.parametrize("text", LINE_DOCS)
def test_split_points_lines(text):
    rng = np.random.default_rng(1)
    for _ in range(200):
        pre, mid, suf = fim.split_points_lines(text, rng)
        assert pre + mid + suf == text
        assert pre == "" or pre.endswith("\n")
        assert mid.strip()  # never a blank-only middle
        assert mid.endswith("\n") or suf == ""  # whole lines; only the unterminated last line lacks "\n"
        assert 1 <= mid.count("\n") + (not mid.endswith("\n")) <= fim.MAX_BLOCK_LINES


def test_split_points_lines_length_mix():
    rng = np.random.default_rng(2)
    text = LINE_DOCS[-1]
    n = [fim.split_points_lines(text, rng)[1].count("\n") for _ in range(2000)]
    assert 0.4 < sum(k == 1 for k in n) / len(n) < 0.6
    assert max(n) == fim.MAX_BLOCK_LINES


def test_plan_char_default_unchanged():
    """span='char' (the default) must draw exactly as the pre-fine-tune code, so data/bin reproduces."""
    texts = [d * 3 for d in LINE_DOCS] * 10

    def old_plan(texts, rng, fim_rate, spm_rate):
        out = []
        for t in texts:
            if rng.random() < fim_rate:
                mode = "spm" if rng.random() < spm_rate else "psm"
                out.append((mode, *fim.split_points(t, rng)))
            else:
                out.append(None)
        return out

    assert fim.plan(texts, np.random.default_rng(5), 0.5, 0.5) == old_plan(texts, np.random.default_rng(5), 0.5, 0.5)


def test_plan_mix_uses_both_spans():
    texts = [LINE_DOCS[-1]] * 400
    plans = [p for p in fim.plan(texts, np.random.default_rng(3), 1.0, 0.5, "mix") if p]
    aligned = sum(p[1] in ("",) or p[1].endswith("\n") and p[2].endswith("\n") for p in plans)
    assert 0.6 < aligned / len(plans) < 0.9  # 70% line-aligned + the few char cuts that happen to align
