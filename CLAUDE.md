# Python code LM from The Stack v2

**Keep this file updated as work progresses.** After each step, update the Status log, the key numbers, and the Gotchas.

## Overview
- Hackathon-style project: train a small Python code language model from scratch.
- Data: The Stack v2 (dedup) Python. It goes through hard filtering, decontamination, exact and MinHash dedup, then a repo-level 80/10/10 split.
- Tokenizer: byte-level BPE.
- Runs: a ~30M pilot, then the real ~125M run with FIM.
- **Compute:**
  - preprocessing and CPU smoke tests run locally (Windows, no NVIDIA GPU, 16 GB RAM);
  - GPU training runs on the **Kaggle free tier** (2x T4 / P100, 30 GPU-h/week, 12h sessions);
  - code auto-selects bf16 (Ampere+) or fp16 + GradScaler (T4).
- **Python:** a 3.12 venv at `.venv`. The system default is 3.15, which is too new for torch. The project is pip-installed editable (`pip install -e .`), so `python -m pipeline.xx` works from anywhere.

## Layout
- `configs/data.yaml`: all pipeline thresholds, dedup params, split ratios, seed.
- `configs/model_30m.yaml`, `configs/model_125m.yaml`, `configs/model_125m_ft.yaml` (FIM fine-tune), `configs/model_125m_cont.yaml` (continued pretraining, the v2 model), `configs/tiny.yaml`: model + train configs. `tiny` is the CPU smoke test.
- `pipeline/`: one script per stage, numbered. Logic lives in importable modules: `filters.py`, `minhash.py`, `common.py`.
  - `00_local_corpus.py`: **dry-run only**. Builds a raw corpus from local stdlib/site-packages `.py` files, no credentials needed.
  - `01_fetch_meta.py`: HF parquet metadata, prefiltered (vendor/generated/size/ext/permissive license), up to ~20 GB of content.
  - `02_fetch_content.py`: Software Heritage S3 gzip blobs (unsigned GETs) to `data/raw/raw_{meta}_{chunk}.parquet`, one per 100k meta rows. Resumable. `run_fetch.sh` drives it alongside 01 and retries crashes (`-X faulthandler`, gives up after 5 failures in a row with no new chunk).
  - `03_filter.py`: heuristic filters + 13-gram decontamination against HumanEval/MBPP. Writes `data/filtered/report.json`.
  - `04_dedup.py`: exact (whitespace-normalized xxh64) + MinHash LSH (128 perms, 16x8 bands, about 0.7 Jaccard) to `data/dedup/`.
  - `05_split.py`: repo-level split, `xxh64(repo_name) % 100` (<80 train, 80–89 val, 90–99 test), to `data/split/{train,val,test}/`.
  - `06_train_tokenizer.py`: BPE vocab 32768 trained on train only, to `data/tok/tokenizer.json`.
  - `07_write_tokens.py`: writes `data/bin/{split}.bin|.idx` and `{split}_fim.bin|.idx`, plus `meta.json`.
  - `08_write_ft_tokens.py`: line-aligned FIM data. `--section ft_tokens` (default) writes the fine-tune data in `data/bin_ft/`; `--section cont_tokens` writes `data/bin_cont/` (`train_cont.bin` = every train doc, mix spans, rate 0.5, plus `val_cont.bin` / `val_plain.bin`). Fine-tune details: `train_ft` takes the last train shards up to `ft_tokens.train_tokens` (FIM rate 0.7, `span: mix`). `val_ft` (same transform) and `val_plain` use the same first ~5M val tokens. All settings are under `ft_tokens` in `configs/data.yaml`.
- `lm/`: `tokenizer.py` (special tokens, pre-tokenizer), `fim.py`, `model.py`, `data.py`, `train.py`, `export.py` (checkpoint → `model.safetensors` fp16 + `config.json` + `tokenizer.json` + model card), `infer.py` (`load` / `complete` / `infill` + CLI on an exported folder; `<FILL>` in the input marks the gap).
- `release/MODEL_CARD.md`: the model card that `lm.export --card` copies to `README.md`.
- `evals/`: `benchmarks.py` (loaders, cached to `data/benchmarks/`), `common.py` (ckpt/tokenizer loading, `generate_text` with stop strings, `pass_at_k`), `ppl.py`, `execution.py`, `humaneval.py`, `mbpp.py`, `fim_infill.py`, `sample.py`.
  - It's named `evals`, not `eval`, so it doesn't shadow the builtin.
  - Every harness writes `<out>.json` (summary) + `<out>.samples.jsonl` (default `runs/eval/`). `--sanity` (humaneval/mbpp/fim_infill) scores canonical vs empty solutions without a model.
- `kaggle/`: `build.py` **generates** `train_30m.ipynb`, `train_125m.ipynb`, `train_125m_ft.ipynb`, `eval.ipynb`. The fine-tune notebook mounts `pycodelm-ftdata` and the base kernel (`--ft-base`, default s2), and passes `--init` to that kernel's newest `final.pt` trained on `train_fim.bin`. With `--user`, it also stages push-ready dataset/kernel folders in `dist/kaggle/`. `--eval-target KERNEL` picks the training kernel the eval mounts. `--quick-eval` caps val ppl at 2000 batches per .bin and runs FIM-single only (pilot runs). See `kaggle/README.md`.
- `tests/`: pytest (56 tests; dry-run-data tests skip if `data_dry/bin` is missing).
- Gitignored data dirs:
  - `data/` for the real pipeline. **Since 2026-12-22 only `split/` (4.2 GB), `bin/` (17 GB), `bin_ft/`, `bin_cont/`, `tok/` and `benchmarks/` remain.** The data files of `raw/`, `filtered/`, `dedup/` (incl. `_sigs`) and `meta/` were deleted on the user's request (~16 GB). Their reports and state files are archived in `data/pipeline_reports/`, which no stage reads (see Gotchas);
  - `data_dry/` for the dry run;
  - `data/bin_ft/`: fine-tune tokens (0.6 GB), uploaded as `pycodelm-ftdata`;
  - `checkpoints/`;
  - `runs/`: Kaggle outputs downloaded per kernel version. The superseded `last.pt` files of `kaggle_30m_v2`, `kaggle_30m_v3`, `kaggle_125m_s1` and `kaggle_125m_cont_s1` were deleted on 2026-12-22; their logs remain, and Kaggle keeps the kernel outputs (`kaggle_30m_v2..v4/`, `kaggle_eval_30m/`, `kaggle_125m_s1/`, `kaggle_125m_s2/`, `kaggle_eval_125m/`, `kaggle_125m_ft/`, `kaggle_eval_125m_ft/`, `kaggle_125m_cont_s1/`, `kaggle_125m_cont_s2/`, `kaggle_eval_125m_cont/`);
  - `data/bin_cont/`: continued-pretraining tokens (6.9 GB), uploaded as `pycodelm-contdata`;
  - `dist/kaggle/`: staged Kaggle folders, plus `ckpt30m/` (the one-off resume dataset);
  - `dist/model/pycodelm-125m-fim/` (v1, the FIM fine-tune) and `dist/model/pycodelm-125m-v2/` (v2, continued pretraining, the current release): exported packages, 249 MB each.
- `logs/`: one log per pipeline stage plus `kaggle_upload_data.log`.

## Commands
Run these from the project root with `.venv\Scripts\python.exe` (shown as `python`):
```
python -m pytest -q
# dry run (no credentials):
python -m pipeline.00_local_corpus --data-root data_dry --max-bytes 50000000
python -m pipeline.03_filter --data-root data_dry
python -m pipeline.04_dedup  --data-root data_dry
python -m pipeline.05_split  --data-root data_dry
python -m pipeline.06_train_tokenizer --data-root data_dry
python -m pipeline.07_write_tokens --data-root data_dry
python -m pipeline.08_write_ft_tokens --data-root data_dry   # FIM fine-tune data (optional)
# real run: same, starting with 01_fetch_meta + 02_fetch_content and no --data-root
# evals (any checkpoint written by lm.train):
python -m evals.ppl --ckpt CK --bin-dir data/bin [--split test] [--fim]
python -m evals.humaneval --ckpt CK --bin-dir data/bin   # also evals.mbpp, evals.fim_infill --kind single|multi|random_light, evals.sample
python -m evals.humaneval --sanity                       # no model: canonical -> 100%, empty -> 0%
python -m evals.fim_infill --kind single --rescore SAMPLES.jsonl --out OUT.json  # re-score saved middles, no model
python -m lm.export --ckpt runs/kaggle_125m_cont_s2/ckpt/final.pt --tokenizer data/bin_cont/tokenizer.json --out dist/model/pycodelm-125m-v2 --card release/MODEL_CARD.md
python -m lm.infer dist/model/pycodelm-125m-v2 --file snippet.py   # completes, or fills the first <FILL>; --rep-penalty P for completion
python kaggle/build.py [--user KAGGLE_USER] [--eval-target KERNEL] [--quick-eval]
# kaggle CLI (Git Bash; -p must be an ABSOLUTE Windows path; <PROJECT_ABS> = the project root with doubled backslashes, <user> = your Kaggle username; the real values are in the gitignored `private/NOTES.md`):
K=.venv/Scripts/kaggle.exe
$K datasets version -p "<PROJECT_ABS>\\dist\\kaggle\\src" -m "msg"   # after code changes
$K kernels push   -p "<PROJECT_ABS>\\dist\\kaggle\\<kernel>"
$K kernels status <user>/<kernel>
$K kernels output <user>/<kernel> -p "<PROJECT_ABS>\\runs\\<name>"
```

## Conventions
- **Dedup before split**, and the split is **repo-level**, so neither near-duplicates nor repos cross splits. `05_split` asserts that repo sets are disjoint.
- **Test split** is only touched for the final report. Use val for development.
- **Tokens:**
  - `uint16`, vocab 32768;
  - special ids are fixed: 0 `<|endoftext|>`, 1 `<|fim_prefix|>`, 2 `<|fim_middle|>`, 3 `<|fim_suffix|>`, 4 `<|pad|>` (`lm/tokenizer.py`);
  - each doc in a `.bin` is followed by EOT;
  - `.idx` is int64 doc start offsets plus a final total.
- **FIM:** rate 0.5, PSM:SPM 50/50, character-level split points, applied *before* tokenization with a fixed seed. Formats are in `lm/fim.py`. The 125M run trains on `train_fim.bin`.
- Pipeline stages write atomically (tmp + rename) and are resumable where it matters (01, 02, 03, 04 signatures).
- Run Python over downloaded data from the project root via `-m` (never from inside a data dir).

## Credentials (env vars, never committed)
- `HF_TOKEN`: a **Write** token since 2026-12-21 (reads the dataset, uploads the model). The HF account must accept the terms at hf.co/datasets/bigcode/the-stack-v2-dedup.
- AWS: **not used**. 02 reads `s3://softwareheritage/content/` anonymously (unsigned). The AWS keys were removed from the User env on 2026-11-23. Only set them again if `fetch.s3_unsigned` is turned off.
- `KAGGLE_API_TOKEN`: new-style Kaggle token (set as a Windows User env var via `setx`; kaggle CLI 2.x picks it up, no `kaggle.json` needed). The account username is deliberately not recorded in this public file.

## Status log
Finished as of 2026-11-20, 15:36:
- [x] Env: py3.12 venv, torch 2.15 CPU, deps, `pip install -e .`, git repo pushed to `origin` = github.com/sdpuffy/LM-python (`main`, 2026-11-23)
- [x] Pipeline scripts 00–07 written. The **dry run ran end to end** on 30 MB of local stdlib (`data_dry/`):
  - filter kept 71% of docs;
  - dedup removed 6.3% (1 exact, 91 near);
  - split train/val/test was 1185/122/72 docs, repo-disjoint (assert passed);
  - BPE gave 32768 vocab, 122/122 val roundtrip OK, 3.94 bytes/token;
  - .bin/.idx and _fim variants were written.
- [x] `lm/model.py` (GPT: RoPE/RMSNorm/SwiGLU/tied, KV-cache generate), `lm/data.py`, `lm/fim.py`, `lm/tokenizer.py`
- [x] `lm/train.py`: AdamW + cosine, bf16/fp16+GradScaler, grad accumulation, DDP, compile flag, CSV log, val + val_fim eval, periodic/SIGTERM/wall-clock checkpointing.
  - **Smoke-tested on CPU:** the tiny config's loss went 8.73 → 6.60.
  - **Resume tested** with `--resume auto`: it continued from step 40 to 60.
- [x] `evals/benchmarks.py`: HumanEval / MBPP-sanitized / HumanEval-infilling loaders. Already used by decontamination in 03.

Finished as of 2026-11-23:
- [x] **Tests:** `tests/` holds 43 tests, all passing. They cover model shapes, param counts, causal mask, KV-cache generate vs no-cache forward, one-batch overfit (loss < 0.1), FIM roundtrip, tokenizer roundtrip, loaders + `.bin/.idx` consistency, one fixture per filter rule, decontamination, MinHash/LSH, pass@k, and execution.
- [x] **Param counts** (instantiated): tiny 2.20M; 30M = **30.29M** (17.70M non-emb); 125M = **124.28M** (99.11M non-emb).
- [x] **Eval harnesses:** `ppl`, `execution`, `humaneval`, `mbpp`, `fim_infill`, `sample`, plus `common`.
  - Full sanity, canonical / empty: HumanEval 164 tasks 100% / 0%; MBPP 257 tasks 100% / 0%; FIM-single 1033 tasks 100% / 2.6%.
  - Every harness was smoke-run on the tiny checkpoint.
- [x] **Kaggle:** `kaggle/build.py` generates the 3 notebooks and stages `dist/kaggle/`.
  - The code ships as a tarball dataset with the benchmarks bundled.
  - 125M sessions are chained via `kernel_sources`; resume copies the newest compatible `last.pt` from `/kaggle/input`.
  - Notebook cells were simulated locally on CPU (paths redirected) with the tiny config: train 5 steps → second session resumed at 5 → 8 → eval notebook with `FINAL_REPORT` produced `report.md`.
- [x] `configs/model_30m.yaml` micro_batch 32 → 16, which avoids OOM on a 16 GB T4. Accumulation is re-derived, so tokens/step are unchanged.

Finished as of 2026-11-23 (later):
- [x] **Credentials check:**
  - `HF_TOKEN`, `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` are set as Windows **User** env vars.
  - HF works: Stack v2 terms accepted, 6 parquet files under `data/Python/`.
  - AWS keys are valid (STS OK), but **signed** S3 GETs from the IAM user we were given are AccessDenied (its IAM policy). **Unsigned** GETs work (bucket is public-read), so 02 now uses unsigned requests (`fetch.s3_unsigned: true`). AWS creds are no longer needed; the AWS env vars were removed 2026-11-23.
  - **Kaggle:** `KAGGLE_API_TOKEN` set (User env); `kaggle datasets list -m` authenticates (2026-11-23).

Finished 2026-11-23, real pipeline stages 01 and 02 started (`logs/01_fetch_meta.log`, `logs/02_fetch_content.log`):
- [x] **02 fixes** before launch:
  - unsigned S3;
  - one raw shard per `shard_rows` (100k) meta rows, `raw_{meta}_{chunk}.parquet` (bounded memory, per-chunk resume);
  - refuses to write a shard if more than `max_err_frac` (20%) of fetches fail;
  - only reads meta shards recorded in `meta/_state.json`, so it's safe alongside 01;
  - 01 writes meta shards atomically.
- [x] **01 DONE 15:29:** 4,276,094 rows, 20.00 GB, 5 meta shards.
  - meta_00000 = train-00001 (1,705,365 rows); meta_00001 = train-00000 (1,703,832); meta_00002 = train-00003 (866,895, trimmed); meta_00003/4 = 1-row overshoot shards (harmless; code since fixed to stop within `max_bytes` of target).
  - HF download speed depends heavily on the network: 1.1 MB/s vs 4.5 MB/s, so ~22 vs ~5 min per 1.44 GB parquet.
- 02 was stopped by a PC shutdown at 15:33 with 6/47 chunks done.

Finished 2026-11-26, **real data pipeline complete** (logs in `logs/02_*.log` … `logs/07_*.log`):
- [x] **02 DONE 14:36:** 47 raw chunks, **4,276,051 docs** (43 NoSuchKey of 4,276,094), 5.4 GB parquet, ~440 docs/s (~3.8 min/chunk).
  - The first restart segfaulted (exit 139) seconds in; a rerun was fine. `run_fetch.sh` now uses `-X faulthandler` and retries (see Gotchas). No crashes after that.
- [x] **03 DONE 15:57:** kept **3,435,410 / 4,276,051 docs (80.3%)**, **15.49 / 20.00 GB (77.4%)**.
  - Rejections (docs): syntax 254,618; comment_frac_low 205,729; bad_path 117,660; too_few_lines 79,812; comment_frac_high 71,923; non_ascii_frac 34,373; autogen 33,404; max_line_len 16,408; numeric_frac 11,572; notebook_export 7,202; mean_line_len 4,483; alnum_frac 3,031; **decontam 289**; reexport_init 135; b64_blob 2.
  - Needed 3 runs: Claude Code's low-memory reaper killed it at 5 workers, then at 3. Now `filter.workers: 3`, and `_process` holds one Python copy of a shard instead of two (stats unchanged, verified on a dry shard).
- [x] **04 DONE 16:24** (26 min, 3 workers): 3,435,410 in → 761 exact dups → 40,513 near dups → **3,394,136 docs, 15.34 GB** (1.2% removed; low because Stack v2 *dedup* is already near-deduped).
  - `04_dedup.py` now honors `dedup.workers` (it was hard-coded to cpu_count−1); set to 3. Signatures are cached in `data/dedup/_sigs/`.
- [x] **05 DONE 16:26**, repo sets disjoint (assert passed):
  - train **2,719,631 docs / 12.24 GB / 677,534 repos** (80.1%);
  - val **333,746 / 1.54 GB / 84,975 repos** (9.8%);
  - test **340,759 / 1.56 GB / 85,057 repos** (10.0%).
- [x] **06 DONE 16:36** (3 min): vocab 32768, **1000/1000 val roundtrip OK**, **3.59 bytes/token** on val (the stdlib dry run gave 3.94).
  - `tokenizer.sample_bytes` lowered 2 GB → **1 GB**: the 2 GB run was killed for low RAM. The 1 GB run bottomed out at ~3.2 GB free.
- [x] **07 DONE ~18:15** (1h37m). `data/bin/` totals 16.2 GB.
  - Verified: every `.idx` total matches its `.bin` length and `meta.json`; docs end in EOT; ids < vocab; 43 tests pass.
  - **train: 3,441,669,509 tokens** (FIM 3,448,268,061), 2,719,631 docs, 3.56 bytes/token. `train.bin` 6.88 GB, `train_fim.bin` 6.90 GB.
  - val: 430,999,241 tokens (FIM 431,809,108). test: 439,371,708 (FIM 440,198,819).
  - Budgets fit in under one epoch: 30M uses 0.6B tokens, 125M uses 2.0B (was 2.5B) of the 3.45B FIM tokens.

Finished 2026-11-26, **Kaggle upload + 30M pilot + 30M eval**:
- [x] **Private datasets**, all `ready`:
  - `<user>/pycodelm-src`: code + benchmarks, now **version 4** (v2 = DDP checkpoint fix, v3 = RNG resume fix, v4 = 125M budget 2.0B, 2026-12-04);
  - `<user>/pycodelm-data`: `data/bin`, 16.2 GB, ~6 min upload at ~50 MB/s;
  - `<user>/pycodelm-30m-ckpt`: the 30M step-620 `last.pt` + `log.csv` (trimmed to ≤620), used once to resume v4. Staged from `dist/kaggle/ckpt30m/`. No longer needed.
- [x] **30M training** (`<user>/pycodelm-train-30m`), 4 kernel versions:
  - **v1 ERROR** in setup: Kaggle auto-extracts the uploaded `pycodelm.tar.gz`. Fixed in the `build.py` `SETUP` cell, which now accepts the tarball or an unpacked tree.
  - **v2 ERROR** at step 940/1144 after ~1h55m: **DDP deadlock** (NCCL all-reduce 10-min timeout).
    - Cause: each rank decided the 25-min wall-clock checkpoint from its own clock, but `save()` is a collective. Rank 0 resets `t_ckpt` only after writing the file, so the clocks drift, and at the 4th save the ranks diverged.
    - Fix: `lm/train.py` all-reduces `[want_stop, want_ckpt]` together.
    - Reached before the hang: val 4.3049 / 2.8308 / 2.3447 at steps 250/500/750, 117k tok/s, 20.6% MFU. Outputs in `runs/kaggle_30m_v2/`.
  - **v3 ERROR** right after resume: `torch.load(map_location=cuda)` moved the saved CPU RNG state to the GPU, and `torch.set_rng_state` rejects it. Fix: `.cpu()`. The real step-620 checkpoint was then resumed locally on CPU. Outputs in `runs/kaggle_30m_v3/`.
  - **v4 COMPLETE ~21:55**, resumed from step 620 via `pycodelm-30m-ckpt`, which was added to `dataset_sources` by hand.
    - The resume matches the original run: val@750 2.3451 vs 2.3447, loss@940 2.1678 vs 2.1674. Saves at steps 740/953 went through with the fix.
    - **Val loss** 2.3451 (750) → 2.1841 (1000) → **2.1416 final** (40-batch estimate). ~96k tok/s this session.
    - Outputs: `runs/kaggle_30m_v4/ckpt/{final.pt,last.pt,log.csv,config.yaml}`.
- [x] **30M eval** (`<user>/pycodelm-eval` v1, `build.py --eval-target pycodelm-train-30m --quick-eval`), 22:04 → 23:37, ~1.5 GPU-h.
  - Outputs: `runs/kaggle_eval_30m/eval/` (`report.md` + per-harness json/jsonl).
  - **val:** loss 2.0983, **0.849 bits/byte** (16M-token cap). **val_fim:** loss 2.1704, 0.878 bpb.
  - **HumanEval:** pass@1 greedy **0.61%** (1/164); T=0.8 pass@1 0.00%, pass@10 0.00%. Generation took 22.5 min.
  - **MBPP:** greedy 0.00%; T=0.8 pass@1 0.02%, pass@10 **0.19%**.
  - **FIM-single:** exact 0.10%, pass@1 0.19%. Expected: the 30M model isn't FIM-trained.
  - **Samples:** 84.6% of finished samples `ast.parse`.
  - The harness was checked by reading samples: prompts intact, bodies executed, sensible errors. Greedy output falls into repetition loops; the model is simply small. The pilot's job was validating the pipeline end to end, and it did.
- **GPU quota used this week: ~5 h of 30** (30M v1–v4 ≈ 3.3 h, eval ≈ 1.6 h), so ~25 h remain until the weekly reset.

**All code changes above are committed and pushed** to `origin/main` (2026-11-26, end of session). The checked-in `kaggle/*.ipynb` are the default (non-quick) builds.

Finished 2026-12-04, **125M s1 launched**:
- [x] **Budget decided: 2.0B tokens** (`configs/model_125m.yaml` `total_tokens: 2_000_000_000`, ~3815 steps at 524,288 tok/step). Chosen so training (~21–25 GPU-h est.) + final eval fit in one Kaggle week.
- [x] `pycodelm-src` **version 4** uploaded (22:47 UTC) with the 2.0B config; health check OK (datasets ready, 43 tests pass).
- [x] **s1 pushed 14:48 local (2026-12-04)**, `pycodelm-train-125m-s1` v1, status RUNNING. Stops itself at 11.5 h (~02:20 local 2026-12-05) with `last.pt`.
- The PC was shut down ~45 min after launch; that doesn't affect the Kaggle run. OOM / first-checkpoint result: see "Next session".

Finished 2026-12-16, **125M s1 collected, s2 launched**:
- [x] **s1 COMPLETE**: hit the 11.5 h wall-clock stop at **step 2010 / 3815** (1.054B tokens). No OOM at micro_batch 8. Outputs are in `runs/kaggle_125m_s1/` (`ckpt/last.pt` 1.49 GB, `log.csv`, kernel log).
  - The DDP checkpoint fix held at 125M: about 27 wall-clock saves (every ~76 steps) plus the final save, no hang.
  - Throughput: ~22k tok/s average including evals (~26k between evals), MFU 17–20%, ~175 steps/h.
  - Val loss (val / val_fim): 3.032/3.052 (250) → 1.971/1.997 (500) → 1.742/1.768 (750) → 1.643/1.667 (1000) → 1.578/1.603 (1250) → 1.530/1.556 (1500) → 1.496/1.521 (1750) → **1.466/1.491 (2000)**. The 30M final was 2.14.
  - Remaining 1805 steps ≈ 10.3 h, so **s2 should finish the run** and s3 shouldn't be needed.
- [x] **s2 pushed 13:45 local (2026-12-16)**, `pycodelm-train-125m-s2` v1, status RUNNING (mounts s1 via `kernel_sources`).

Finished 2026-12-17, **125M training complete, final eval launched**:
- [x] **s2 COMPLETE**: resumed from s1 `last.pt` at step 2010 (loss 1.444 → 1.439 at 2020, continuous), ran to **step 3814** (1.9996B tokens), `final.pt` saved; ~10 h session, no wall-clock stop. s3 not needed. Outputs in `runs/kaggle_125m_s2/` (`ckpt/{final.pt,last.pt,log.csv,config.yaml}`, kernel log).
  - Throughput ~27.6k tok/s between evals (~23k incl. evals), MFU ~21%.
  - Val loss (val / val_fim): 1.442/1.466 (2250) → 1.421/1.446 (2500) → 1.405/1.429 (2750) → 1.390/1.415 (3000) → 1.379/1.404 (3250) → 1.372/1.396 (3500) → 1.366/1.390 (3750) → **1.3656/1.3896 final (3814)**.
- [x] **Final eval pushed 2026-12-17**: `pycodelm-eval` **v2**, full (no `--quick-eval`), `FINAL_REPORT = True`, `--eval-target pycodelm-train-125m-s2`. Status RUNNING at push.
  - **v2 is being cancelled**: whole-split val + test ppl (~1.74B tokens) on one T4 is ~14–19 h by itself, past the 12 h session limit, so HumanEval/MBPP/FIM would never run.
  - **Fix (commit 36bd02d):** `PPL_MAX_BATCHES = 4000` (65M tokens per .bin, val and test alike) and two GPU lanes in parallel: gpu0 runs ppl + HumanEval + MBPP, gpu1 runs FIM single/multi/random_light + samples. A failed harness no longer stops the others. Estimate ~6–7 h. v3 is pushed once v2 stops.

Finished 2026-12-18, **125M final eval collected** (`pycodelm-eval` capped two-lane run, started 06:11 UTC, COMPLETE, `FAILED: none`). Outputs in `runs/kaggle_eval_125m/eval/` (`report.md` + per-harness json/jsonl, kernel log).

| metric | 30M pilot | **125M final** |
|---|---|---|
| val loss / bpb | 2.0983 / 0.849 | **1.3373 / 0.5411** |
| val_fim loss / bpb | 2.1704 / 0.878 | 1.3632 / 0.5516 |
| test loss / bpb | n/a | **1.3349 / 0.5404** |
| test_fim loss / bpb | n/a | 1.3614 / 0.5512 |
| HumanEval pass@1 greedy | 0.61% | **3.66%** (6/164) |
| HumanEval pass@1 / pass@10 (T=0.8, n=20) | 0.00% / 0.00% | 1.65% / **5.82%** |
| MBPP pass@1 greedy | 0.00% | 0.39% |
| MBPP pass@1 / pass@10 (T=0.8) | 0.02% / 0.19% | 0.49% / **4.27%** |
| FIM-single exact / pass@1 (as run) | 0.10% / 0.19% | 0.10% / 0.58% |
| FIM-single, **first-line truncated** (rescored locally) | n/a | **16.2% / 11.9%** |
| FIM-multi exact / pass@1 | n/a | 0.02% / 0.12% |
| FIM random_light exact / pass@1 | n/a | 0.00% / 0.00% |
| samples ast.parse (finished) | 84.6% | 85.7% |

- ppl: 65.5M tokens per .bin (4000 batches). Test is within 0.003 loss of val, so there's no sign of split leakage or val overfitting.
- HumanEval greedy passes are the easy tasks (23, 28, 29, 34, 35, 53). Greedy failures: AssertionError 99, SyntaxError 27, IndentationError 11.
- **The FIM scores as run measure stopping, not infilling.** The model almost never emits EOT after a short middle: 1014/1033 single-line middles are multi-line, median 771 chars, running to `--max-new 256`. Training uses random character-level spans (about 1/3 of a doc), so a one-line middle followed by EOT is rare. Cutting each middle at its first newline gives 16.2% exact and 11.9% pass@1, against the empty-middle baseline of 2.6%. Since 2026-12-18, `evals/fim_infill.py --kind single` reports both numbers: the raw ones as `exact_match` / `pass@1`, the first-line ones as `exact_match_line` / `pass@1_line`. `report.md` gets a matching row. `--rescore` reproduced the Kaggle raw numbers exactly; the rescored summary is in `runs/kaggle_eval_125m/eval_rescored/`.
- Generation times on one T4: HumanEval 29 min, MBPP 58 min, FIM-single 63 min, FIM-multi 5.95 h, random_light 9 min. Total run ~7.2 h.

Finished 2026-12-18, **FIM fine-tune launched** (commit 522d717):
- **Why:** the 125M model doesn't end short infills with EOT (see the final eval above).
- **Fix:** `lm/fim.py` gains `span="lines"|"mix"`:
  - "lines" cuts at line boundaries only: the prefix ends with `\n`, the middle is 1 line (50%) or 2–15 whole lines starting at a non-blank line;
  - "mix" is 70% lines, 30% char;
  - the default `"char"` draws exactly as before (tested), so `data/bin` reproduces.
- **`pipeline/08_write_ft_tokens.py`** wrote `data/bin_ft` in 3.5 min: `train_ft` 301M tokens (236,933 docs, train shards 40–45), `val_ft` 5.40M, `val_plain` 5.39M (4,000 val docs).
- **`lm/train.py --init CKPT`** loads weights only (fresh optimizer and schedule, step 0) and logs a step-0 baseline eval. `--resume auto` still wins if `last.pt` exists.
- **Kaggle `RESUME` cell** now matches `config.data.train` as well as `config.model`. Without that, the fine-tune would have resumed s2's `last.pt` at step 3814 and stopped at once.
- **Config `model_125m_ft.yaml`:** 250M tokens, 476 steps, lr 1.5e-4, warmup 5%, eval every 100 steps on `val_ft.bin` + `val_plain.bin`.
- **Checks:**
  - 53 tests pass;
  - a local tiny simulation of the ft notebook cells initialized from `final.pt` and correctly ignored the base `last.pt`;
  - a CPU smoke run from the real s2 `final.pt` gave step-0 val_ft 1.355 and val_plain 1.516 (4-batch estimates).
- **Uploads:** `pycodelm-src` **version 5**; new private dataset `<user>/pycodelm-ftdata`.
- **Kernel:** `pycodelm-train-125m-ft` v1 pushed 16:13 local, **COMPLETE ~19:00** (2.7 h, 476 steps, 249.6M tokens, ~24k tok/s incl. evals). Outputs in `runs/kaggle_125m_ft/` (`ckpt/{final.pt,last.pt,log.csv,config.yaml}`, kernel log).
  - `--init` loaded s2 `final.pt` (step 3814). The RESUME cell correctly ignored s2's `last.pt`.
  - Val (val_ft / val_plain, 40 batches): **1.3917 / 1.3656 (step 0)** → 1.3998 / 1.3775 (100, a bump at peak LR) → 1.3966 / 1.3745 (200) → 1.3903 / 1.3682 (300) → 1.3853 / 1.3634 (400) → **1.3834 / 1.3615 (476)**.
  - So there's no forgetting: plain val ends 0.004 *below* the base model. val_ft moves only a little because the EOT/boundary tokens that changed are a tiny share of all tokens. The real test is the generation eval.
- **Eval:** `pycodelm-eval` **v4** pushed ~19:10 local (`--eval-target pycodelm-train-125m-ft`, `FINAL_REPORT = False`), **COMPLETE 21:57** (~2.8 h, `FAILED: none`). Outputs in `runs/kaggle_eval_125m_ft/eval/`.

**FIM fine-tune results** (base = `runs/kaggle_eval_125m/`; the success criteria are met except MBPP, which dipped):

| metric | base 125M | **125M + FIM ft** |
|---|---|---|
| val loss / bpb (65.5M tok) | 1.3373 / 0.5411 | **1.3331 / 0.5394** |
| val_fim loss / bpb | 1.3632 / 0.5516 | 1.3594 / 0.5501 |
| FIM-single exact / pass@1 (as generated) | 0.10% / 0.58% | **16.17% / 19.75%** |
| FIM-single first-line exact / pass@1 | 16.2% / 11.9% | 18.20% / 22.07% |
| FIM-multi exact / pass@1 | 0.02% / 0.12% | **3.13% / 4.35%** |
| FIM random_light exact / pass@1 | 0 / 0 | 0 / 0 |
| single middles ≤ 1 line / median chars | 1.8% / 769 | **71.3% / 30** |
| HumanEval greedy | 3.66% (6/164) | 3.05% (5/164; lost task 23) |
| HumanEval T=0.8 pass@1 / pass@10 | 1.65% / 5.82% | 1.62% / 5.98% |
| MBPP greedy | 0.39% | 0.00% |
| MBPP T=0.8 pass@1 / pass@10 | 0.49% / 4.27% | 0.39% / **3.07%** |
| samples parse (finished) | 85.7% (7/48 finished) | 46.7% (15/48 finished) |

- **Stopping is fixed.** Middles now have the right indentation and end cleanly. Generation time: FIM-single 13 min (was 63), FIM-multi 2.1 h (was 5.95 h).
- **MBPP dipped**: 13 vs 20 tasks have any passing sample, and 20 vs 25 passing samples overall. That's small counts, close to noise, but possibly a real small cost.
- The **samples parse rate** is on 15 vs 7 finished samples out of 48, so it's too small to mean anything.
- random_light stays 0: long arbitrary spans are beyond this model.
- The report doc's FIM section, summary and next steps were updated with these numbers (2026-12-18).

Finished 2026-12-18, **model packaged** (local only, not uploaded anywhere):
- `lm/export.py` wrote `dist/model/pycodelm-125m-fim/` from the fine-tune's `final.pt`:
  - `model.safetensors` fp16, 248.6 MB, 124,278,528 params, sha256 `cc5930a1…`;
  - `config.json`, `tokenizer.json`, and `README.md` = `release/MODEL_CARD.md`.
- **Checked:** the export's logits match `evals.common.load_model` on the original checkpoint to within 0.0075, with argmax identical everywhere. The tied head stays tied after loading.
- **CPU try-out** (`lm.infer`, ~9 s per call): 2 of 4 hand-written infills stopped cleanly and were correct. The others ran on, which fits ~20% pass@1.
- `safetensors` was added to `requirements.txt`. 2 new tests in `tests/test_export.py`.
- No license is chosen for the weights (the card says so). Uploading anywhere (e.g. HF) is the user's call.

Started 2026-12-18 late, **decoding fixes** (step 2 of the user's "package, then improve decoding" plan):
- **Greedy failure analysis** (ft model, saved Kaggle samples):
  - HumanEval: 93/164 are AssertionError with no repetition; only ~16 are repetition loops.
  - MBPP: ~207/257 greedy outputs are long and repetitive. Typical pattern: the function, then numbered copies (`square_perimeter2`, …) until `--max-new`, cut mid-line, so a SyntaxError.
- **Trim rules tested offline, NOT adopted** (prototype in the session scratchpad, not in the repo). The rules:
  - HumanEval: cut at the first non-indented line, then drop trailing lines until it parses;
  - MBPP: keep leading defs/imports, stop at a non-def statement or a repeated def name, then drop trailing blocks until it parses.
  - The ft model's HumanEval was unchanged (5/164, pass@10 5.98%), and MBPP pass@10 went 3.07% → 3.42%. Base model MBPP greedy 1 → 3/257.
  - **Conclusion:** the runaway outputs were already wrong, so correctness, not stopping, is the bottleneck.
- **Repetition penalty added** (`GPT.generate(repetition_penalty=…)`, CTRL rule, generated tokens only, never the prompt). It's plumbed through `generate_ids` / `generate_text`, `--rep-penalty` on humaneval/mbpp (saved in the summary), and `lm.infer --rep-penalty`. Default 1.0 = unchanged. New exact test vs a step-by-step reference.
- **Repetition-penalty sweep DONE 2026-12-21** (local CPU, greedy, ft `final.pt`, outputs in `runs/decoding_sweep/`). p=1.0 reproduces Kaggle exactly (same 5 HumanEval tasks, 0 MBPP).

| penalty | HumanEval greedy | MBPP greedy | MBPP median output chars |
|---|---|---|---|
| 1.0 | 5/164 (28, 29, 34, 35, 53) | 0/257 | 1464 |
| 1.1 | **6/164** (+7) | 3/257 (406, 412, 414) | 782 |
| 1.2 | 4/164 (22, 28, 34, 53) | **4/257** (105, 113, 141, 412) | 324 |
| 1.3 | 4/164 | 0/257 | 386 |

  - **Conclusion: not adopted as a default.** The penalty shortens the runaway MBPP outputs 2–4x but the pass counts move by 1–4 tasks, mostly different tasks at each setting: noise-level, the same story as the trim rules. Correctness, not repetition, is the bottleneck. Default stays 1.0; `--rep-penalty 1.1` is a harmless option for `lm.infer` users. Not worth Kaggle sampling time to confirm.
  - Two sweep loops ran the p1.1–1.3 configs at the same time (the original loop wasn't dead after the laptop slept, it was paused). Greedy is deterministic, so both wrote identical results; the gen_seconds for those configs are inflated about 2x.
  - **Windows modern standby pauses local jobs** (the laptop slept 2026-12-19 12:50 → 2026-12-21 11:58; MBPP p1.0's `gen_seconds` 216,982 includes that).

Finished 2026-12-21, **pushed, HF upload blocked, continued pretraining prepared** (the user's "do those 3 in order": push → upload → train on more tokens):
- [x] **Pushed** all local commits to `origin/main`.
- [x] **Uploaded to Hugging Face** (2026-12-21): private repo `sdpuffy/pycodelm-125m-fim` (https://huggingface.co/sdpuffy/pycodelm-125m-fim), **Apache-2.0** (the user's choice), with the card's license and HF metadata. The weights' sha256 on HF matches the local file (`cc5930a1…`). The first try got 403: the old fine-grained `HF_TOKEN` couldn't write, and the HF site wouldn't let the user add repo permissions to it, so the user replaced `HF_TOKEN` (User env) with a **Write** token. Making the repo public is the user's call (HF site settings).
- **Continued pretraining** (in place of "pretrain on the unseen 1.4B, then redo the FIM fine-tune"):
  - Training samples random windows, so there's no fixed "unseen 1.4B"; 2.0B random windows of 3.45B covered roughly half the tokens. The new run is 1.4B more tokens over **all** train docs (total 3.4B ≈ 1 epoch).
  - Its data uses line-aligned "mix" FIM at rate 0.5 (`08 --section cont_tokens` → `data/bin_cont/`: `train_cont.bin` 3,446,686,639 tokens, `val_cont.bin` 5.39M, `val_plain.bin` 5.39M; 46 min locally). So the result should both know more and stop short infills, with no separate fine-tune afterwards.
  - `configs/model_125m_cont.yaml`: `--init` from s2 `final.pt`, 2670 steps, LR re-warmed to 3e-4 (2% warmup), cosine to 3e-5.
  - Kaggle: dataset `pycodelm-contdata` (private); `pycodelm-src` version 6; kernels `pycodelm-train-125m-cont-s1` (mounts s2) and `-cont-s2` (mounts cont-s1 and s2; resumes cont-s1's `last.pt`, checked by simulating the cells with fake checkpoints).
  - CPU smoke run from s2 `final.pt`: step-0 val_cont 1.516 / val_plain 1.516 (4 batches), first losses 1.64 / 1.37, so the init loads.
  - Budget: ~11.5 h (s1, ~1.0B tokens) + ~5 h (s2) + eval ~3 h ≈ 20 of the ~24.5 GPU-h left.
  - **cont-s1 COMPLETE 05:56 on 2026-12-22** (pushed 18:15 the day before): hit the 11.5 h wall-clock stop at **step 2442 / 2670** (1.28B tokens). Faster than estimated: ~26.5k tok/s between evals, MFU ~20.7%. Outputs in `runs/kaggle_125m_cont_s1/` (`ckpt/last.pt`, `log.csv`, kernel log).
    - Val (val_cont / val_plain, 40 batches): **1.3844 / 1.3656 (step 0 = base s2)** → 1.4136 / 1.3972 (250, the re-warmed LR bump) → 1.4066 / 1.3904 (500) → 1.3951 / 1.3788 (750) → 1.3840 / 1.3678 (1000) → 1.3718 / 1.3552 (1250) → 1.3615 / 1.3453 (1500) → 1.3509 / 1.3346 (1750) → 1.3423 / 1.3261 (2000) → **1.3357 / 1.3196 (2250)**. Plain val is already 0.046 below the base model.
  - **cont-s2 COMPLETE 07:57 on 2026-12-22** (pushed 05:58): resumed cont-s1's `last.pt` at step 2442 and ran to **step 2670** (1.40B tokens), `final.pt` saved. Outputs in `runs/kaggle_125m_cont_s2/`.
    - Val (val_cont / val_plain): 1.3311 / 1.3150 (2500) → **1.3295 / 1.3134 final (2670)**, vs 1.3844 / 1.3656 for the base model and 1.3834(val_ft) / 1.3615 for the FIM fine-tune. So plain val is 0.052 below the base model.
  - **Eval `pycodelm-eval` v5 pushed 07:59, COMPLETE 11:05 on 2026-12-22** (2.4 h, `FAILED: none`) (`--eval-target pycodelm-train-125m-cont-s2`, `FINAL_REPORT = False`). Outputs in `runs/kaggle_eval_125m_cont/eval/`.

**Continued pretraining results: the new best model** (v2; same val/benchmarks as the earlier tables):

| metric | base 125M | FIM ft (v1) | **125M + 1.4B cont (v2)** |
|---|---|---|---|
| val loss / bpb (65.5M tok) | 1.3373 / 0.5411 | 1.3331 / 0.5394 | **1.2862 / 0.5204** |
| val_fim loss / bpb | 1.3632 / 0.5516 | 1.3594 / 0.5501 | **1.3133 / 0.5314** |
| test loss / bpb | 1.3349 / 0.5404 | not measured | **1.2834 / 0.5196** |
| test_fim loss / bpb | 1.3614 / 0.5512 | not measured | **1.3110 / 0.5308** |
| HumanEval greedy | 3.66% (6/164) | 3.05% (5/164) | 3.05% (5/164: 23, 28, 29, 35, 53) |
| HumanEval T=0.8 pass@1 / pass@10 | 1.65% / 5.82% | 1.62% / 5.98% | **2.10% / 7.57%** (18 tasks with any pass, was 13) |
| MBPP greedy | 0.39% | 0.00% | 0.39% (1/257) |
| MBPP T=0.8 pass@1 / pass@10 | 0.49% / 4.27% | 0.39% / 3.07% | **0.66% / 4.82%** (21 tasks with any pass, was 13) |
| FIM-single exact / pass@1 (as generated) | 0.10% / 0.58% | 16.17% / 19.75% | **27.49% / 34.95%** |
| FIM-single first-line exact / pass@1 | 16.2% / 11.9% | 18.20% / 22.07% | 28.56% / 35.53% |
| FIM-multi exact / pass@1 | 0.02% / 0.12% | 3.13% / 4.35% | **5.49% / 8.22%** |
| FIM random_light exact / pass@1 | 0 / 0 | 0 / 0 | 1.22% / 1.22% |
| single middles one line / median chars | 1.8% / 769 | 71.3% / 30 | **85.7% / 25** |
| samples parse (finished) | 85.7% | 46.7% | 72.7% (11/48 finished) |

- **Line-aligned FIM inside pretraining beats a separate fine-tune**: it stops better (85.7% vs 71.3% one-line middles) at a lower line-FIM share (35% of docs vs 49%) while the extra tokens lift everything else. No MBPP regression this time.
- Greedy HumanEval stays at 5/164; the gains show in sampling (pass@10 +1.6 points) and infilling.
- Eval timings: HumanEval 62 min, MBPP 28 min, FIM-single 10 min, FIM-multi 1.9 h, random_light 6 min, samples 1 min.
- **Test split** (`pycodelm-eval` v6, `ONLY_PPL = True` + `FINAL_REPORT = True`, 2026-12-22, ~20 min, outputs in `runs/kaggle_eval_125m_cont_test/eval/`): test is within 0.003 of val again, and val reproduced v5 exactly.
- **Packaged and uploaded:** `dist/model/pycodelm-125m-v2/` (sha256 `f20d78ba…`; export logits within 0.006 of the checkpoint, argmax identical) is commit "v2" on the HF repo (public since 2026-12-22) `sdpuffy/pycodelm-125m-fim`. v1 stays in the repo history. The card (`release/MODEL_CARD.md`) now describes v2 and compares all three models.
- **GPU quota:** cont-s1 11.5 h + cont-s2 ~2 h + eval ~3.1 h ≈ 16.6 h, so about **8 h are left** this week (reset 2026-12-18 per the user, so the next reset is around 2026-12-25).

## Next session: start here (state at 2026-12-22)
- **The project is complete.** Everything is committed and pushed (`main` = `origin/main`); nothing is running locally or on Kaggle.
- **Best model: v2** (continued pretraining, Status log 2026-12-22): checkpoint `runs/kaggle_125m_cont_s2/ckpt/final.pt`, package `dist/model/pycodelm-125m-v2/`. It beats the FIM fine-tune (v1) on every metric, infilling included; v1 is kept only for history.
- **Released:** HF repo `sdpuffy/pycodelm-125m-fim` (public, Apache-2.0, v2 is the head commit) and this GitHub repo (public, Apache-2.0 `LICENSE`).
- **Report doc:** up to date with v2 and the test-split numbers.
- **Private details** (Kaggle username, local paths, report-doc link, pre-rewrite history backup) live in `private/NOTES.md`, which is gitignored. Never move them back into a tracked file.
- **Decoding fixes are done** (Status log): neither trim rules nor a repetition penalty helps meaningfully, so the model's quality, not its decoding, is the limit.
- **Open options, the user decides:**
  - train a bigger model (~350M) with line-aligned `span: mix` FIM from the start, reusing `data/bin_cont` (the 125M model has seen ~1 epoch, so size beats more epochs). This needs a fresh GPU week;
- **GPU quota:** ~7.5 GPU-h left this week after the test-split eval; the weekly limit resets around 2026-12-25.

## Resume checklist (what's left, in order)
1. ~~Credentials~~, ~~data pipeline 01–07~~, ~~Kaggle upload~~, ~~30M pilot + eval~~: all done.
2. ~~**Decide the 125M token budget**~~: **decided 2026-12-04: 2.0B** (Option B). Background:
   - **Speed estimate.** At ~1.01 GFLOP/token (6·124.28M + attention at ctx 2048) and the 30M's measured 17–21% MFU on 2x T4, the run is ~27–31k tok/s, so 2.5B tokens take **~26–31 GPU-h**. The earlier 22 h figure assumed 25% MFU. The larger matmuls might reach that, but it's unmeasured.
   - **Option A** (keep 2.5B): s1 + s2 this week (~23 h), s3 after the weekly reset. Resume via `kernel_sources` works across weeks.
   - **Option B**: set `train.total_tokens` to 2.0B in `configs/model_125m.yaml` (~21–25 GPU-h), which might fit this week. That needs a rebuild + `pycodelm-src` version upload.
3. ~~**125M run**~~ **done 2026-12-17** (s1 + s2, final val 1.3656). Original notes: (s1 launched 2026-12-04 14:48): `kaggle kernels push -p "<abs>\dist\kaggle\pycodelm-train-125m-s1"`, then `-s2`, `-s3` once each previous session finishes (each mounts the previous one via `kernel_sources`).
   - Each session stops at 11.5 h and checkpoints every 25 min.
   - Check the first ~10 min for OOM. `micro_batch: 8` at ctx 2048 hasn't been tried on a T4 yet. Fallback: `EXTRA = "--set train.micro_batch=4"` in the first cell.
   - Download after each session: `kaggle kernels output <user>/pycodelm-train-125m-sN -p "<abs path>"`.
4. ~~**Final eval**~~ **done 2026-12-18**, results in the Status log. Original notes: `python kaggle/build.py --user <user> --eval-target pycodelm-train-125m-sN` (no `--quick-eval`), set `FINAL_REPORT = True` in `dist/kaggle/pycodelm-eval/pycodelm-eval.ipynb`, and push.
   - The full eval (whole val + test ppl, FIM single/multi/random_light) may take several GPU-h. Budget for it.
   - Then `kaggle kernels output <user>/pycodelm-eval -p "<abs path>"` and record `report.md` here.
5. ~~**FIM fine-tune**~~ **done 2026-12-18**: FIM-single pass@1 went 0.58% → 19.75%, FIM-multi 0.12% → 4.35% (Status log).
6. ~~**Continued pretraining**~~ **done 2026-12-22**: +1.4B tokens with line-aligned FIM; FIM-single pass@1 34.95%, HumanEval pass@10 7.57%, val 1.2862 (Status log). Released as v2.

## Gotchas
- Env vars set via Windows settings only reach processes started *after* the parent app (VS Code / Windows Terminal) restarts. If a session doesn't see them, load them in Git Bash: `export HF_TOKEN="$(powershell -NoProfile -c "[Environment]::GetEnvironmentVariable('HF_TOKEN','User')" | tr -d '\r')"` (same for `KAGGLE_API_TOKEN`).
- 02 can **segfault intermittently** (exit 139, seen 2026-11-26 seconds into a chunk; an immediate rerun was fine). `run_fetch.sh` runs it with `-X faulthandler` and retries, giving up after 5 crashes in a row with no new chunk. Check the log for a `Fatal Python error` traceback to find the culprit.
- **Claude Code's low-memory reaper** kills background jobs when free RAM gets critically low while the session is idle, even where Windows would just page. It hit 03 twice and 06 once. Keep heavy stages at ~3 workers. To run without the reaper, start Claude Code with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1`, or run the stage in your own terminal.
- **03_filter RAM:** with the default 5 workers (cpu_count−1) each worker sits at ~1.8–2 GB and free RAM drops to ~200 MB. On 2026-11-26 Claude Code killed it for low memory after 5/47 shards. Use `filter.workers: 3` (or close other apps).
- **06 tokenizer RAM:** `sample_bytes: 2 GB` was killed by Claude Code's low-memory reaper about 2 min in, while still counting words, with nothing written (2026-11-26). HF BPE word counts for 2 GB of code don't fit next to the OS in 16 GB.
- Run 02_fetch_content (hours) in the background, via `pipeline/run_fetch.sh`. It's resumable if interrupted (loses at most the current 100k chunk).
- Background jobs started from a Claude Code session die when that session or terminal closes. 02 and 03 resume; 07 restarts from scratch (~1h40m).
- HF parquet downloads go into `data/hf_cache` in bursts (xet chunks). A stalled-looking `.incomplete` file isn't necessarily stuck: measure over ~1 min. A killed download is **not** resumed: it restarts under a new `.incomplete` name. Delete the old one.
- **kaggle CLI on Windows:** pass `-p` an **absolute Windows path** (`-p "C:\\...\\dist\\kaggle\\src"`). A relative path breaks its temp-file path (`No such file or directory: ...\.kaggle-uploads\dist/kaggle/src_...json`). The CLI is `.venv/Scripts/kaggle.exe` (not on PATH). Upload ran at ~50 MB/s.
- **Time a Kaggle eval before launching it.** Forward-only throughput on one T4 is ~107k tok/s at 30M (ctx 1024) and an estimated ~25–35k tok/s at 125M (ctx 2048). Generation timings at 30M: HumanEval n=20 ~23 min, MBPP ~25 min, FIM-single (1033 tasks) ~30 min. FIM-multi has 5815 tasks.
- **Kaggle auto-extracts archives** in uploaded datasets: `pycodelm-src` shows up as an unpacked tree. The setup cell handles both. Don't rely on the `.tar.gz` existing under `/kaggle/input`.
- **GPU/DDP-only bugs can't be caught locally**: there's no CUDA, and `lm/train.py` hard-codes NCCL. Both 30M failures (the checkpoint deadlock, the CUDA RNG state on resume) only appeared on Kaggle. After touching `train.py`'s DDP, save or resume code, watch the first ~10 min of the next Kaggle run, and the first wall-clock checkpoint.
- **A fine-tune kernel mounts its base run's output, `last.pt` included.** The `RESUME` cell picks a `last.pt` only if both `config.model` and `config.data.train` match. Keep a fine-tune's `data.train` file name distinct from its base run's, or it resumes the base run and stops immediately.
- **Every DDP decision that leads to a collective must be all-reduced.** `save()` calls `all_gather_object`, so ranks must agree on when to save, not just on when to stop.
- `build.py` also rewrites the checked-in `kaggle/*.ipynb` with fresh random cell ids. If nothing else changed, `git checkout -- kaggle/*.ipynb`.
- **`build.py` regenerates `dist/kaggle/*/kernel-metadata.json`.** Any hand-added `dataset_sources` entry (like `pycodelm-30m-ckpt`) disappears on rebuild.
- **`kaggle kernels output` only returns files after the kernel finishes.** There's no mid-run log over the CLI; use the notebook page in a browser. Kernels go to `ERROR` on any failed cell, and the outputs written so far (checkpoints, `log.csv`) are still downloadable.
- **Kaggle mount paths**: datasets appear under `/kaggle/input/datasets/<user>/<slug>/` (or `/kaggle/input/<slug>/`), kernel outputs under `/kaggle/input/notebooks/<user>/<kernel>/`. The notebooks glob `/kaggle/input/**`, so both work.
- `git` is not on the PowerShell PATH. Use the Bash tool (Git Bash) for git.
- GitHub rejects pushes whose author email is private. The repo-local `user.email` is set to the no-reply `178960932+sdpuffy@users.noreply.github.com`; keep it.
- xxhash functions need `bytes`, not `str`. Always `.encode("utf-8", "surrogatepass")`.
- The dry-run corpus only drew from the stdlib (it hits 30 MB before reaching site-packages). Stdlib's own `site-packages/` paths are rejected by the `bad_path` rule, which is expected.
- PowerShell treats native stderr (logging) as errors, so run the pipeline through Git Bash or ignore the NativeCommandError noise.
- The training-time `mfu` prints `nan` on CPU (no peak-FLOPs entry). That's expected.
- `torchrun` / `torch.distributed.run` fails on Windows (this torch build has no libuv). The notebooks only use it when there are >1 GPUs; otherwise they launch `lm.train` directly.
- Never run a generated notebook's setup cell against the local venv: its `pip install -e /tmp/src` re-points the editable install. Fix with `python -m pip install --no-deps -e .`.
- Tied embeddings make the init loss with `targets == inputs` well below ln(V). Use independent targets when checking init loss.
- `sample.py` output can contain characters the Windows console can't encode. It reconfigures stdout with `backslashreplace`.
- **The base 125M model (s2) doesn't stop FIM middles with EOT** on short infills. It was trained on random character-level spans. Score its single-line infilling with first-line truncation, or the scores fall below the empty baseline. The FIM fine-tune (`kaggle_125m_ft`) fixes this, so for it the as-generated scores are meaningful.
- **val_ft loss barely moves during a stopping fine-tune** (1.392 → 1.383), because the EOT and boundary tokens it fixes are a tiny share of all tokens. Judge it by the generation eval, not the loss.
- FIM-single "empty" pass rate is 2.6%, not 0%. A few removed lines are redundant. That's expected.
- **Line-aligned FIM belongs in pretraining.** Mixing it into continued pretraining (rate 0.5, "mix" spans) gave better stopping than the dedicated 250M-token fine-tune, with no MBPP cost. For a new run, use `span: mix` from the start.
- **125M on Kaggle 2x T4 runs ~26.5k tok/s** between evals, so an 11.5 h session covers ~1.28B tokens (the first estimate assumed ~23k).
- `evals.common.load_model(ckpt, device)` needs a `torch.device`, not a string (`"cpu"` raises AttributeError). `lm.infer.load` takes a string.
- **Uploads to HF can drop the connection** (WinError 10054, seen 2026-12-22 on the first request). Nothing is half-written; just retry.
- **Stages 01–04 must start clean if ever re-run.** Their outputs were deleted on 2026-12-22. 01 skips work recorded in `data/meta/_state.json`, and 03 skips any shard with a `.stats.json`, so those files were moved to `data/pipeline_reports/` and must not be copied back. A re-run means re-downloading ~20 GB (01 + 02, ~4 h) before 03–05. Anything built from `split/` onwards (06–08) still works as is.
