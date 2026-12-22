"""Generate the Kaggle notebooks and (optionally) push-ready dataset/kernel folders.

    python kaggle/build.py                       # (re)write kaggle/*.ipynb only
    python kaggle/build.py --user KAGGLE_USER    # also stage dist/kaggle/ for `kaggle ... push/create`

Staged layout (see kaggle/README.md for the push commands):
  dist/kaggle/src/              pycodelm.tar.gz (code + cached benchmarks) + dataset-metadata.json
  data/bin/dataset-metadata.json              (the token data is uploaded in place)
  dist/kaggle/<kernel-slug>/    notebook + kernel-metadata.json, one folder per session
Sessions of a run are chained with kernel_sources: session k mounts session k-1's output, and the
resume cell copies the newest compatible last.pt from /kaggle/input into the out dir.
"""
from __future__ import annotations

import argparse
import json
import sys
import tarfile
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "kaggle"
DIST = ROOT / "dist" / "kaggle"
SRC_DIRS = ["lm", "evals", "pipeline", "configs", "tests"]
SRC_FILES = ["pyproject.toml"]

SETUP = r'''import glob, json, os, shutil, subprocess, sys, tarfile
import torch

# code: the pycodelm-src dataset; data: the pycodelm-data dataset (has meta.json).
# Kaggle auto-extracts uploaded archives, so the code arrives either as pycodelm.tar.gz or as
# an already-unpacked tree. Either way, copy it to a writable dir for `pip install -e`.
SRC = "/tmp/src"
tar = glob.glob("/kaggle/input/**/pycodelm.tar.gz", recursive=True)
trees = [os.path.dirname(os.path.dirname(p)) for p in glob.glob("/kaggle/input/**/lm/train.py", recursive=True)
         if os.path.exists(os.path.join(os.path.dirname(os.path.dirname(p)), "pyproject.toml"))]
assert tar or trees, "attach the pycodelm-src dataset"
if os.path.exists(SRC):
    shutil.rmtree(SRC)
if tar:
    os.makedirs(SRC)
    with tarfile.open(tar[0]) as tf:
        tf.extractall(SRC)
else:
    shutil.copytree(trees[0], SRC)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", SRC], check=True)
metas = [p for p in glob.glob("/kaggle/input/**/meta.json", recursive=True) if os.path.exists(os.path.join(os.path.dirname(p), "val.bin"))]
assert metas, "attach the pycodelm-data dataset"
BIN = os.path.dirname(metas[0])
print("src", (tar or trees)[0], "| data", BIN, "| gpus", torch.cuda.device_count(),
      [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])'''

RESUME = r'''import yaml
OUT = "/kaggle/working/ckpt"
os.makedirs(OUT, exist_ok=True)
want = yaml.safe_load(open(os.path.join(SRC, CONFIG)))
best, best_step = None, -1
for p in glob.glob("/kaggle/input/**/last.pt", recursive=True):
    ck = torch.load(p, map_location="cpu", weights_only=False)
    # same model AND same training data: a fine-tune must not resume its base run's last.pt
    same = ck["config"]["model"] == want["model"] and ck["config"]["data"]["train"] == want["data"]["train"]
    if same and ck["step"] > best_step:
        best, best_step = p, ck["step"]
    del ck
if best and not os.path.exists(os.path.join(OUT, "last.pt")):
    for f in ("last.pt", "log.csv"):
        if os.path.exists(os.path.join(os.path.dirname(best), f)):
            shutil.copy(os.path.join(os.path.dirname(best), f), os.path.join(OUT, f))
    print(f"resuming from {best} (step {best_step})")
else:
    print("starting fresh" if not best else "out dir already has last.pt")'''

TRAIN = r'''ngpu = torch.cuda.device_count()
launch = f"-m torch.distributed.run --standalone --nproc_per_node {ngpu}" if ngpu > 1 else ""  # DDP on 2xT4
cmd = (f"cd {SRC} && {sys.executable} {launch} -m lm.train --config {CONFIG} --bin-dir {BIN} "
       f"--out-dir {OUT} --resume auto {EXTRA}")
print(cmd, flush=True)
rc = subprocess.run(cmd, shell=True).returncode
assert rc == 0, f"training exited with code {rc} (checkpoints so far are in {OUT})"'''

AFTER = r'''import csv
rows = list(csv.DictReader(open(os.path.join(OUT, "log.csv"))))
for r in rows[-5:] + [r for r in rows if r["val"]][-3:]:
    print(r)
print("finished" if os.path.exists(os.path.join(OUT, "final.pt")) else
      "NOT finished: run the next session (it mounts this output and resumes)")'''

EVAL_FIND = r'''# newest final.pt (else last.pt) among attached inputs
cks = glob.glob("/kaggle/input/**/final.pt", recursive=True) or glob.glob("/kaggle/input/**/last.pt", recursive=True)
assert cks, "attach the training notebook's output"
CKPT = max(cks, key=lambda p: torch.load(p, map_location="cpu", weights_only=False)["step"])
EV = "/kaggle/working/eval"
os.makedirs(EV, exist_ok=True)
print("evaluating", CKPT)

def run(args):
    cmd = f"cd {SRC} && {sys.executable} -m {args}"
    print(">>", cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True)'''

EVAL_RUN = r'''# Two lanes, one per GPU, run in parallel (sequentially if there is only one GPU).
# A failing harness is recorded and the lane moves on; the report cell raises at the end.
import threading, time
CAP = "" if PPL_MAX_BATCHES is None else f"--max-batches {PPL_MAX_BATCHES}"
lane_a = [f"evals.ppl --ckpt {CKPT} --bin-dir {BIN} --split val --fim {CAP} --out {EV}/ppl_val.json"]
if FINAL_REPORT:  # test split: final report only (same cap as val)
    lane_a.append(f"evals.ppl --ckpt {CKPT} --bin-dir {BIN} --split test --fim {CAP} --out {EV}/ppl_test.json")
lane_a += [f"evals.humaneval --ckpt {CKPT} --bin-dir {BIN} --n {N_SAMPLES} --out {EV}/humaneval.json",
           f"evals.mbpp --ckpt {CKPT} --bin-dir {BIN} --n {N_SAMPLES} --out {EV}/mbpp.json"]
lane_b = [f"evals.fim_infill --ckpt {CKPT} --bin-dir {BIN} --kind {k} --out {EV}/fim_{k}.json" for k in FIM_KINDS]
lane_b.append(f"evals.sample --ckpt {CKPT} --bin-dir {BIN} --out {EV}/samples.json")
if ONLY_PPL:  # perplexity only: val on one GPU, test (FINAL_REPORT) on the other
    lane_a, lane_b = lane_a[:1], lane_a[1:2]
FAILED = []
T0 = time.time()

def run_lane(tag, gpu, cmds):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED="1")
    for args in cmds:
        t = time.time()
        print(f"[{tag}] >> {args}", flush=True)
        p = subprocess.Popen(f"cd {SRC} && {sys.executable} -m {args}", shell=True, env=env,
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(f"[{tag}] {line}", end="", flush=True)
        rc = p.wait()
        print(f"[{tag}] rc={rc} in {(time.time() - t) / 60:.1f} min (total {(time.time() - T0) / 3600:.2f} h)",
              flush=True)
        if rc:
            FAILED.append(args.split()[0] + " " + args.split("--out ")[-1])

if torch.cuda.device_count() >= 2:
    th = [threading.Thread(target=run_lane, args=(n, g, c)) for n, g, c in (("gpu0", 0, lane_a), ("gpu1", 1, lane_b))]
    [t.start() for t in th]
    [t.join() for t in th]
else:
    run_lane("gpu0", 0, lane_a + lane_b)
print("FAILED:", FAILED or "none")'''

EVAL_REPORT = r'''def load(name):
    p = os.path.join(EV, name)
    return json.load(open(p)) if os.path.exists(p) else None

lines = ["| metric | value |", "|---|---|"]
for split in ("val", "test"):
    r = load(f"ppl_{split}.json")
    if r:
        for k in (split, f"{split}_fim"):
            if k in r:
                lines.append(f"| {k} loss / bits-per-byte | {r[k]['loss']:.4f} / {r[k]['bits_per_byte']:.4f} |")
for b in ("humaneval", "mbpp"):
    r = load(f"{b}.json")
    if r:
        for k, v in r.items():
            if k.startswith("pass@"):
                lines.append(f"| {b} {k} | {100 * v:.2f}% |")
for kind in FIM_KINDS:
    r = load(f"fim_{kind}.json")
    if r:
        lines.append(f"| FIM {kind} exact / pass@1 | {100 * r['exact_match']:.2f}% / {100 * r['pass@1']:.2f}% |")
        if "pass@1_line" in r:
            lines.append(f"| FIM {kind} first-line exact / pass@1 | {100 * r['exact_match_line']:.2f}% / {100 * r['pass@1_line']:.2f}% |")
r = load("samples.json")
if r:
    lines.append(f"| samples ast.parse rate (finished) | {100 * r['parse_rate_finished']:.1f}% |")
report = "\n".join(lines)
open(os.path.join(EV, "report.md"), "w").write(f"checkpoint: {CKPT}\n\n" + report + "\n")
print(report)
assert not FAILED, f"harnesses failed: {FAILED}"'''


FT_INIT = r'''# Inputs of a run on top of the base model: the dataset holding this config's data.train
# (pycodelm-ftdata: train_ft.bin, pycodelm-contdata: train_cont.bin) and the base run's final.pt
# (mounted via kernel_sources). The base checkpoint is the newest final.pt trained on train_fim.bin.
# A later session also mounts the previous one; the RESUME cell then wins over --init.
import yaml
TRAIN_FILE = yaml.safe_load(open(os.path.join(SRC, CONFIG)))["data"]["train"]
fts = glob.glob(f"/kaggle/input/**/{TRAIN_FILE}", recursive=True)
assert fts, f"attach the dataset holding {TRAIN_FILE}"
BIN = os.path.dirname(fts[0])
base = [(torch.load(p, map_location="cpu", weights_only=False), p)
        for p in glob.glob("/kaggle/input/**/final.pt", recursive=True)]
base = [(ck["step"], p) for ck, p in base if ck["config"]["data"]["train"] == BASE_TRAIN]
assert base, f"attach the base run's output (a final.pt trained on {BASE_TRAIN})"
INIT = max(base)[1]
EXTRA = f"{EXTRA} --init {INIT}"
print("data", BIN, "| init", INIT, "(step", max(base)[0], ")")'''


def train_nb(name: str, config: str, extra: str, note: str, ft: bool = False):
    head = f'CONFIG = "{config}"\nEXTRA = "{extra}"  # e.g. "--set train.micro_batch=4"'
    if ft:
        head += '\nBASE_TRAIN = "train_fim.bin"  # the base run whose final.pt is the init'
    return new_notebook(cells=[
        new_markdown_cell(f"# pycodelm: train {name}\n\n{note}\n\nAccelerator: **GPU T4 x2**. Inputs: "
                          "`pycodelm-src`, `pycodelm-data`, and (sessions 2+) the previous session's output. "
                          "Checkpoints go to `/kaggle/working/ckpt` (saved every 25 min and at the 11.5 h "
                          "wall-clock limit)."),
        new_code_cell(head), new_code_cell(SETUP), *([new_code_cell(FT_INIT)] if ft else []),
        new_code_cell(RESUME), new_code_cell(TRAIN), new_code_cell(AFTER)])


QUICK_EVAL = False  # set by --quick-eval: capped val ppl + FIM-single only (pilot runs; saves GPU quota)


def eval_nb():
    if QUICK_EVAL:
        fim_kinds, cap = '["single"]  # quick eval', '2000  # per .bin: 2000 x 8 x ctx tokens'
    else:
        # full split ppl (~1.7B tokens) does not fit a 12 h session at 125M on one T4; 4000 x 8 x 2048 = 65M tok/.bin
        fim_kinds, cap = '["single", "multi", "random_light"]', '4000  # per .bin cap (None = whole split)'
    knobs = (f'FINAL_REPORT = False\nONLY_PPL = False  # True: val (+ test) ppl only, no benchmarks\n'
             f'N_SAMPLES = 20  # pass@10 from n=20 at T=0.8\n'
             f'FIM_KINDS = {fim_kinds}\nPPL_MAX_BATCHES = {cap}')
    return new_notebook(cells=[
        new_markdown_cell("# pycodelm: evaluation\n\nInputs: `pycodelm-src`, `pycodelm-data`, and the training "
                          "notebook output with the checkpoint. Set `FINAL_REPORT = True` only for the final "
                          "125M report (it scores the **test** split). Model-generated code is executed here, "
                          "inside the disposable Kaggle VM."),
        new_code_cell(knobs),
        new_code_cell(SETUP), new_code_cell(EVAL_FIND), new_code_cell(EVAL_RUN), new_code_cell(EVAL_REPORT)])


NOTEBOOKS = {
    "train_30m": lambda: train_nb("30M pilot", "configs/model_30m.yaml", "",
                                  "~600M tokens of plain (non-FIM) data; fits in one session."),
    "train_125m": lambda: train_nb("125M (FIM)", "configs/model_125m.yaml", "",
                                   "~2.5B tokens of `train_fim.bin`; needs ~2-3 chained sessions."),
    "train_125m_ft": lambda: train_nb("125M FIM fine-tune", "configs/model_125m_ft.yaml", "",
                                      "250M tokens of `train_ft.bin` (line-aligned short FIM middles), "
                                      "initialized from the 125M run's `final.pt`; one session (~3 h).",
                                      ft=True),
    "train_125m_cont": lambda: train_nb("125M continued pretraining", "configs/model_125m_cont.yaml", "",
                                        "1.4B more tokens of `train_cont.bin` (all train docs, line-aligned "
                                        "\"mix\" FIM at rate 0.5), initialized from the 125M run's `final.pt`; "
                                        "two chained sessions (~17 h).", ft=True),
    "eval": eval_nb,
}


def write_nb(nb, path: Path):
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbformat.validate(nb)
    path.parent.mkdir(parents=True, exist_ok=True)
    nbformat.write(nb, str(path))


def stage(user: str, sessions_125m: int, eval_target: str, ft_base: str):
    # code tarball (+ cached benchmarks so evals need no internet)
    from evals.benchmarks import INFILL_KINDS, load_humaneval, load_humaneval_infilling, load_mbpp
    load_humaneval(), load_mbpp()
    for k in ("single", "multi", "random_light"):
        assert k in INFILL_KINDS
        load_humaneval_infilling(k)
    src = DIST / "src"
    src.mkdir(parents=True, exist_ok=True)
    with tarfile.open(src / "pycodelm.tar.gz", "w:gz") as tf:
        filt = lambda ti: None if "__pycache__" in ti.name else ti
        for d in SRC_DIRS:
            tf.add(ROOT / d, d, filter=filt)
        for f in SRC_FILES:
            tf.add(ROOT / f, f)
        tf.add(ROOT / "data" / "benchmarks", "data/benchmarks", filter=filt)
    (src / "dataset-metadata.json").write_text(json.dumps(
        {"title": "pycodelm-src", "id": f"{user}/pycodelm-src", "licenses": [{"name": "other"}]}, indent=2))

    bin_dir = ROOT / "data" / "bin"
    if bin_dir.exists():
        (bin_dir / "dataset-metadata.json").write_text(json.dumps(
            {"title": "pycodelm-data", "id": f"{user}/pycodelm-data", "licenses": [{"name": "other"}]}, indent=2))
    else:
        print("note: data/bin missing; run the pipeline before creating the data dataset")
    for sub, slug in (("bin_ft", "pycodelm-ftdata"), ("bin_cont", "pycodelm-contdata")):
        if (ROOT / "data" / sub).exists():
            (ROOT / "data" / sub / "dataset-metadata.json").write_text(json.dumps(
                {"title": slug, "id": f"{user}/{slug}", "licenses": [{"name": "other"}]}, indent=2))

    datasets = [f"{user}/pycodelm-src", f"{user}/pycodelm-data"]
    kernels = [("pycodelm-train-30m", "train_30m", None)]
    for s in range(1, sessions_125m + 1):
        prev = f"{user}/pycodelm-train-125m-s{s - 1}" if s > 1 else None
        kernels.append((f"pycodelm-train-125m-s{s}", "train_125m", prev))
    kernels.append(("pycodelm-train-125m-ft", "train_125m_ft", [f"{user}/{ft_base}"]))
    # continued pretraining: session 1 starts from the base final.pt, session 2 also mounts session 1
    kernels.append(("pycodelm-train-125m-cont-s1", "train_125m_cont", [f"{user}/{ft_base}"]))
    kernels.append(("pycodelm-train-125m-cont-s2", "train_125m_cont",
                    [f"{user}/pycodelm-train-125m-cont-s1", f"{user}/{ft_base}"]))
    kernels.append(("pycodelm-eval", "eval", f"{user}/{eval_target}"))
    extra_data = {"train_125m_ft": [f"{user}/pycodelm-ftdata"], "train_125m_cont": [f"{user}/pycodelm-contdata"]}
    for slug, nb_name, source in kernels:
        d = DIST / slug
        write_nb(NOTEBOOKS[nb_name](), d / f"{slug}.ipynb")
        meta = {"id": f"{user}/{slug}", "title": slug, "code_file": f"{slug}.ipynb", "language": "python",
                "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4",
                "dataset_sources": datasets + extra_data.get(nb_name, []),
                "kernel_sources": source if isinstance(source, list) else [source] if source else [],
                "competition_sources": []}
        (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print(f"staged {DIST}: " + ", ".join(k[0] for k in kernels))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", default=None, help="Kaggle username; stages dist/kaggle when given")
    ap.add_argument("--sessions-125m", type=int, default=3)
    ap.add_argument("--eval-target", default="pycodelm-train-30m",
                    help="kernel whose output the eval notebook mounts (e.g. pycodelm-train-125m-s3)")
    ap.add_argument("--quick-eval", action="store_true",
                    help="eval notebook: cap val ppl at 2000 batches/.bin and run FIM-single only")
    ap.add_argument("--ft-base", default="pycodelm-train-125m-s2",
                    help="kernel whose final.pt the FIM fine-tune and the continued pretraining start from")
    args = ap.parse_args()
    global QUICK_EVAL
    QUICK_EVAL = args.quick_eval
    for name, make in NOTEBOOKS.items():
        write_nb(make(), HERE / f"{name}.ipynb")
    print("wrote", ", ".join(f"kaggle/{n}.ipynb" for n in NOTEBOOKS))
    if args.user:
        sys.path.insert(0, str(ROOT))
        stage(args.user, args.sessions_125m, args.eval_target, args.ft_base)


if __name__ == "__main__":
    main()
