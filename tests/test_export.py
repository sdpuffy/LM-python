import json

import torch

from lm.export import export
from lm.infer import complete, infill, load
from lm.model import GPT, GPTConfig


def _logits(m, ids):
    with torch.no_grad():
        out = m.eval()(ids)
    return out[0] if isinstance(out, tuple) else out


def _ckpt(tmp_path):
    torch.manual_seed(0)
    cfg = GPTConfig(vocab_size=32768, d_model=32, n_layers=2, n_heads=4, ctx_len=64)
    model = GPT(cfg)
    sd = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}  # as a compiled run saves it
    path = tmp_path / "final.pt"
    torch.save({"model": sd, "model_config": cfg.to_dict(), "step": 7,
                "config": {"data": {"train": "train_ft.bin"}}}, path)
    return model, path


def test_export_roundtrip(tmp_path, dry_bin):
    model, ck = _ckpt(tmp_path)
    out = tmp_path / "pkg"
    info = export(ck, dry_bin / "tokenizer.json", out, dtype="fp32")
    assert info["num_params"] == model.num_params()
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["special_tokens"]["<|fim_middle|>"] == 2 and cfg["source"]["step"] == 7

    loaded, tok = load(out, "cpu")
    assert loaded.lm_head.weight is loaded.tok_emb.weight  # still tied after loading
    ids = torch.randint(5, 32768, (1, 16))
    assert torch.equal(_logits(model, ids), _logits(loaded, ids))

    assert isinstance(complete(loaded, tok, "def f(x):\n", max_new=5), str)
    assert isinstance(infill(loaded, tok, "def f(x):\n", "\nprint(f(1))\n", max_new=5), str)


def test_export_fp16_close(tmp_path, dry_bin):
    model, ck = _ckpt(tmp_path)
    export(ck, dry_bin / "tokenizer.json", tmp_path / "pkg", dtype="fp16")
    assert (tmp_path / "pkg" / "model.safetensors").stat().st_size < 2.1 * model.num_params()
    loaded, _ = load(tmp_path / "pkg", "cpu")
    ids = torch.randint(5, 32768, (1, 16))
    assert (_logits(model, ids) - _logits(loaded, ids)).abs().max() < 0.05
