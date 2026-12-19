import math

import pytest
import torch
import yaml

from lm.model import GPT, GPTConfig

from .conftest import ROOT


def tiny(**kw):
    cfg = dict(vocab_size=64, d_model=32, n_layers=2, n_heads=4, ctx_len=64)
    cfg.update(kw)
    torch.manual_seed(0)
    return GPT(GPTConfig(**cfg))


@pytest.mark.parametrize("name,target", [("model_30m", 30e6), ("model_125m", 124e6)])
def test_param_counts(name, target):
    mc = yaml.safe_load(open(ROOT / "configs" / f"{name}.yaml", encoding="utf-8"))["model"]
    with torch.device("meta"):
        n = GPT(GPTConfig(**mc)).num_params()
    assert abs(n - target) / target < 0.10, n


def test_shapes_and_initial_loss():
    m = tiny()
    x = torch.randint(0, 64, (3, 16))
    logits, loss = m(x, torch.randint(0, 64, (3, 16)))
    assert logits.shape == (3, 16, 64)
    assert abs(loss.item() - math.log(64)) < 0.5  # ~uniform at init


def test_causal_mask():
    m = tiny().eval()
    x = torch.randint(0, 64, (1, 20))
    y = x.clone()
    y[0, 12] = (y[0, 12] + 1) % 64
    with torch.no_grad():
        a, _ = m(x, x)
        b, _ = m(y, y)
    assert torch.allclose(a[0, :12], b[0, :12], atol=1e-5)
    assert not torch.allclose(a[0, 12:], b[0, 12:], atol=1e-5)


def test_kv_cache_generate_matches_full_forward():
    m = tiny().eval()
    prompt = torch.randint(0, 64, (2, 7))
    out = m.generate(prompt, 20, temperature=0.0)
    seq = prompt
    with torch.no_grad():
        for _ in range(20):
            logits, _ = m(seq, seq)
            seq = torch.cat([seq, logits[:, -1].argmax(-1, keepdim=True)], 1)
    assert out.tolist() == seq[:, 7:].tolist()


def test_repetition_penalty_matches_reference():
    """Penalty 1 changes nothing; otherwise greedy follows the CTRL rule on generated tokens only."""
    m = tiny().eval()
    prompt = torch.randint(0, 64, (2, 7))
    assert m.generate(prompt, 20, repetition_penalty=1.0).tolist() == m.generate(prompt, 20).tolist()
    p = 100.0  # tied embeddings make a random model repeat its last token; overcome that
    out = m.generate(prompt, 20, temperature=0.0, repetition_penalty=p)
    seq = prompt
    with torch.no_grad():
        for _ in range(20):
            logits, _ = m(seq, seq)
            lg = logits[:, -1].clone()
            for b in range(seq.shape[0]):
                for t in set(seq[b, 7:].tolist()):  # generated so far, prompt excluded
                    lg[b, t] = lg[b, t] / p if lg[b, t] > 0 else lg[b, t] * p
            seq = torch.cat([seq, lg.argmax(-1, keepdim=True)], 1)
    assert out.tolist() == seq[:, 7:].tolist()
    assert out.tolist() != m.generate(prompt, 20).tolist()  # the penalty did something here


def test_generate_respects_ctx_len():
    m = tiny(ctx_len=16).eval()
    out = m.generate(torch.zeros(2, 10, dtype=torch.long), 50, temperature=1.0)
    assert out.shape == (2, 6)


def test_overfit_one_batch():
    m = tiny()
    torch.manual_seed(1)
    x = torch.randint(0, 64, (4, 33))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(300):
        _, loss = m(x[:, :-1], x[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, loss.item()


def test_train_init_from_checkpoint(tmp_path):
    """--init loads weights only: a new run starts at step 0 from the source weights."""
    import subprocess
    import sys

    import numpy as np

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    np.random.default_rng(0).integers(5, 300, size=20_000, dtype=np.uint16).tofile(bin_dir / "train.bin")
    np.random.default_rng(1).integers(5, 300, size=5_000, dtype=np.uint16).tofile(bin_dir / "val.bin")

    def run(out, *extra):
        cmd = [sys.executable, "-m", "lm.train", "--config", str(ROOT / "configs" / "tiny.yaml"),
               "--bin-dir", str(bin_dir), "--out-dir", str(out), "--max-steps", "3",
               "--set", "train.eval_every=1000", *extra]
        r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        assert r.returncode == 0, r.stderr[-2000:]
        return r.stdout

    run(tmp_path / "a")
    src = torch.load(tmp_path / "a" / "last.pt", weights_only=False)
    assert src["step"] == 3
    out = run(tmp_path / "b", "--init", str(tmp_path / "a" / "last.pt"), "--max-steps", "1")
    assert "initialized weights from" in out
    ck = torch.load(tmp_path / "b" / "last.pt", weights_only=False)
    assert ck["step"] == 1  # fresh counter, not 3 + 1
