# Kaggle runs

The notebooks in this folder are **generated**: edit `kaggle/build.py`, then run `python kaggle/build.py`.

| notebook | inputs | does |
|---|---|---|
| `train_30m.ipynb` | `pycodelm-src`, `pycodelm-data` | 30M pilot on `train.bin` (~600M tokens, one session) |
| `train_125m.ipynb` | same + previous session's output | 125M on `train_fim.bin` (~2.5B tokens, 2–3 chained sessions) |
| `eval.ipynb` | same + training output | val ppl/bpb (test too if `FINAL_REPORT=True`), HumanEval, MBPP, HumanEval-infilling, samples → `eval/report.md` |

How the notebooks behave:
- **Code** is shipped as a tarball dataset (`pycodelm-src`). It includes the cached benchmark JSONL, so the evals need no internet.
- **Data** is `data/bin/` uploaded as-is (`pycodelm-data`).
- **Resume:** every session copies the newest compatible `last.pt` found under `/kaggle/input` into `/kaggle/working/ckpt` and runs `--resume auto`.
- **Checkpoints** are written every 25 min and at 11.5 h, before Kaggle's 12 h limit.
- **Launch:** 2 GPUs use DDP via `torch.distributed.run`; 1 GPU launches `lm.train` directly.

## One-time setup
1. Kaggle token: set `KAGGLE_API_TOKEN` (new-style token; kaggle CLI >= 2.x), or put `kaggle.json` in `~/.kaggle/`, or set `KAGGLE_USERNAME` / `KAGGLE_KEY`.
2. After the data pipeline (01–07) has produced `data/bin/`, stage everything:
   ```
   python kaggle/build.py --user <kaggle-username>
   kaggle datasets create -p dist/kaggle/src        # code + benchmarks (re-upload: kaggle datasets version -p ... -m msg)
   kaggle datasets create -p data/bin               # token data (several GB)
   ```

## Runs
Push one kernel at a time. Wait for each to finish (`kaggle kernels status <user>/<slug>`) before pushing the next one that mounts its output.
```
kaggle kernels push -p dist/kaggle/pycodelm-train-30m
python kaggle/build.py --user <u> --eval-target pycodelm-train-30m && kaggle kernels push -p dist/kaggle/pycodelm-eval
kaggle kernels push -p dist/kaggle/pycodelm-train-125m-s1      # then -s2, -s3 until the log says "finished"
python kaggle/build.py --user <u> --eval-target pycodelm-train-125m-s2   # whichever session finished
# set FINAL_REPORT = True in dist/kaggle/pycodelm-eval/*.ipynb for the final run, then push it
kaggle kernels output <u>/pycodelm-eval -p runs/kaggle_eval
```

## Notes
- **Accelerator:** `kernel-metadata.json` requests `machine_shape: NvidiaTeslaT4` (T4 x2). If your CLI version ignores that field, pick **GPU T4 x2** in the notebook UI.
- **Internet:** it's enabled, but not needed after setup (`--no-deps` install, benchmarks bundled).
- **OOM:** if a run hits OOM, set `EXTRA = "--set train.micro_batch=4"` in the first cell. Gradient accumulation is re-derived, so the optimization is unchanged.
- **Sandboxing:** generated code runs inside the Kaggle VM, with a subprocess, a timeout and rlimits. Don't run the HumanEval/MBPP harnesses on a machine you care about.
