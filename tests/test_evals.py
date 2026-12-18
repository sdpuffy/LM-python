import pytest
import torch

from evals import common, execution
from evals.benchmarks import CACHE
from lm.model import GPT, GPTConfig


def test_pass_at_k():
    assert common.pass_at_k(20, 0, 1) == 0.0
    assert common.pass_at_k(20, 20, 10) == 1.0
    assert common.pass_at_k(20, 5, 1) == pytest.approx(0.25)
    assert common.pass_at_k(5, 2, 2) == pytest.approx(0.7)  # 1 - C(3,2)/C(5,2)


def test_truncate_at_stops():
    s = "    return x\n\ndef other():\n    pass\n# trailing"
    assert common.truncate_at_stops(s, ["\ndef ", "\n#"]) == "    return x\n"
    assert common.truncate_at_stops(s, []) == s
    assert common.cut_at_eot([5, 6, 0, 7]) == [5, 6]


def test_fim_first_line_scoring():
    from evals import fim_infill
    assert fim_infill.first_line("    x = 1\n    y = 2\n") == "    x = 1\n"
    assert fim_infill.first_line("    x = 1") == "    x = 1"
    assert fim_infill.first_line("") == ""
    t = {"prompt": "def f():\n", "suffix": "    return x\n", "entry_point": "f",
         "test": "def check(c):\n    assert c() == 1\n", "canonical_solution": "    x = 1\n"}
    rows = [{"task_id": "t", "middle": "    x = 1\n    x = 2\n", "target": t["canonical_solution"]}]
    s = fim_infill.score([t], rows, "single", 10.0)
    assert (s["exact_match"], s["pass@1"]) == (0.0, 0.0)  # runs past the target line
    assert (s["exact_match_line"], s["pass@1_line"]) == (1.0, 1.0)
    assert "pass@1_line" not in fim_infill.score([t], [dict(rows[0])], "multi", 10.0)


def test_execution():
    assert execution.run("assert 1 + 1 == 2\n")["passed"]
    r = execution.run("assert 1 == 2, 'nope'\n")
    assert not r["passed"] and "AssertionError" in r["result"]
    assert execution.run("while True:\n    pass\n", timeout=2)["result"] == "timeout"
    assert [r["passed"] for r in execution.run_many(["pass", "raise SystemExit(1)"])] == [True, False]


@pytest.mark.skipif(not (CACHE / "humaneval.jsonl").exists(), reason="benchmarks not cached")
def test_humaneval_mbpp_sanity_subset():
    from evals.benchmarks import load_humaneval, load_mbpp
    from evals.humaneval import he_program, sanity
    from evals.mbpp import mbpp_program
    he = sanity("he", load_humaneval()[:8], he_program, lambda t: t["canonical_solution"], 20)
    assert he["canonical_pass"] == 1.0 and he["empty_pass"] == 0.0
    mb = sanity("mbpp", load_mbpp()[:8], mbpp_program, lambda t: t["code"], 20)
    assert mb["canonical_pass"] == 1.0 and mb["empty_pass"] == 0.0


def test_checkpoint_load_and_generate(tmp_path, dry_bin):
    cfg = GPTConfig(vocab_size=32768, d_model=32, n_layers=1, n_heads=2, ctx_len=64)
    m = GPT(cfg)
    sd = {"_orig_mod." + k: v for k, v in m.state_dict().items()}  # as saved from a compiled model
    torch.save({"model": sd, "model_config": cfg.to_dict()}, tmp_path / "ck.pt")
    m2 = common.load_model(tmp_path / "ck.pt", torch.device("cpu"))
    tok = common.load_tok(dry_bin)
    outs = common.generate_text(m2, tok, "def f(x):\n", n=3, temperature=1.0, max_new=20, stops=["\ndef "])
    assert len(outs) == 3 and all(isinstance(o, str) and "\ndef " not in o for o in outs)
    g = common.generate_text(m2, tok, "x" * 500, max_new=30)  # prompt longer than ctx is left-truncated
    assert isinstance(g[0], str)
