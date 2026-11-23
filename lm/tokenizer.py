"""Tokenizer definition + special tokens. Byte-level BPE with a code-aware pre-tokenizer."""
from __future__ import annotations

from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers

EOT = "<|endoftext|>"
FIM_PREFIX = "<|fim_prefix|>"
FIM_MIDDLE = "<|fim_middle|>"
FIM_SUFFIX = "<|fim_suffix|>"
PAD = "<|pad|>"
SPECIALS = [EOT, FIM_PREFIX, FIM_MIDDLE, FIM_SUFFIX, PAD]  # ids 0..4, in this order
EOT_ID, FIM_PREFIX_ID, FIM_MIDDLE_ID, FIM_SUFFIX_ID, PAD_ID = range(5)

# Chunks: newline runs | whitespace not followed by non-space (trailing / all-but-last of an
# indent run) | optional space + identifier | single digit | optional space + punctuation run |
# any leftover whitespace. Indentation therefore becomes its own learnable chunk.
PRETOKENIZE_REGEX = (
    r"[\r\n]+"
    r"|[ \t]+(?![^ \t\r\n])"
    r"| ?[\p{L}_][\p{L}\p{N}_]*"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{N}_]+"
    r"|[ \t]+"
)


def build_empty() -> Tokenizer:
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(PRETOKENIZE_REGEX), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    return tok


def load(path: str | Path) -> Tokenizer:
    tok = Tokenizer.from_file(str(path))
    for i, s in enumerate(SPECIALS):
        assert tok.token_to_id(s) == i, f"special token {s} has id {tok.token_to_id(s)}, expected {i}"
    return tok
