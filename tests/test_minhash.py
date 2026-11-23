import numpy as np

from pipeline.minhash import UnionFind, band_keys, exact_hash, jaccard_estimate, perm_params, signature

BASE = "\n".join(f"def func_{i}(a, b):\n    total = a * {i} + b\n    return total - {i % 7}\n"
                 for i in range(40))


def _sig(t):
    a, b = perm_params(128, 1337)
    return signature(t, 5, a, b)


def test_exact_hash_whitespace_invariant():
    assert exact_hash("x = 1\n\n  y = 2") == exact_hash("x = 1 y = 2 ")
    assert exact_hash("x = 1") != exact_hash("x = 2")


def test_near_duplicate_high_jaccard():
    near = BASE.replace("func_3(", "renamed(").replace("return total - 5", "return total - 6", 1)
    other = "\n".join(f"class Thing{i}:\n    name = 'item{i}'\n    size = [{i}, {i + 1}]\n" for i in range(40))
    s0, s1, s2 = _sig(BASE), _sig(near), _sig(other)
    assert jaccard_estimate(s0, s1) > 0.8
    assert jaccard_estimate(s0, s2) < 0.3
    keys = band_keys(np.stack([s0, s1, s2]), 16, 8)
    assert (keys[:, 0] == keys[:, 1]).any()
    assert not (keys[:, 0] == keys[:, 2]).any()


def test_signature_deterministic_and_short_text():
    assert (_sig(BASE) == _sig(BASE)).all()
    assert _sig("x").shape == (128,)


def test_union_find():
    uf = UnionFind(5)
    uf.union(0, 1)
    uf.union(3, 4)
    uf.union(1, 4)
    assert uf.find(0) == uf.find(3)
    assert uf.find(2) != uf.find(0)
    assert uf.union_groups(np.array([7, 2, 7, 9, 2], dtype=np.uint64)) == 2
    assert uf.find(2) == uf.find(0)
