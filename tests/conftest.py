from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DRY_BIN = ROOT / "data_dry" / "bin"


@pytest.fixture
def dry_bin():
    if not (DRY_BIN / "tokenizer.json").exists():
        pytest.skip("dry-run data missing (run the dry-run pipeline first)")
    return DRY_BIN
