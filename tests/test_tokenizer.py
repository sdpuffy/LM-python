from lm.tokenizer import SPECIALS, load

SAMPLES = [
    "def f(x):\n\tif x:\n\t\treturn 'é✓'\n    return None  \n",
    "class A:\n        pass\n\n\n# comment with unicode: 日本語\nx = 0x1F + 3.5e-2\n",
    "",
    "   \n\r\n\t \n",
]


def test_specials_and_roundtrip(dry_bin):
    tok = load(dry_bin / "tokenizer.json")
    for i, s in enumerate(SPECIALS):
        assert tok.token_to_id(s) == i
    assert tok.get_vocab_size() == 32768
    for s in SAMPLES:
        ids = tok.encode(s, add_special_tokens=False).ids
        assert tok.decode(ids) == s
    assert tok.encode("<|endoftext|>", add_special_tokens=False).ids == [0]
