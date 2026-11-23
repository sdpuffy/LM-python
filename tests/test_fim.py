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
