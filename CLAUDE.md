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
- `configs/model_30m.yaml`, `configs/model_125m.yaml`, `configs/tiny.yaml`: model + train configs. `tiny` is the CPU smoke test.
- `pipeline/`: one script per stage, numbered. Logic lives in importable modules: `filters.py`, `minhash.py`, `common.py`.
  - `00_local_corpus.py`: **dry-run only**. Builds a raw corpus from local stdlib/site-packages `.py` files, no credentials needed.
  - `01_fetch_meta.py`: HF parquet metadata, prefiltered (vendor/generated/size/ext/permissive license), up to ~20 GB of content.
  - `02_fetch_content.py`: Software Heritage S3 gzip blobs (unsigned GETs) to `data/raw/raw_{meta}_{chunk}.parquet`, one per 100k meta rows. Resumable. `run_fetch.sh` drives it alongside 01.
  - `03_filter.py`: heuristic filters + 13-gram decontamination against HumanEval/MBPP. Writes `data/filtered/report.json`.
  - `04_dedup.py`: exact (whitespace-normalized xxh64) + MinHash LSH (128 perms, 16x8 bands, about 0.7 Jaccard) to `data/dedup/`.
  - `05_split.py`: repo-level split, `xxh64(repo_name) % 100` (<80 train, 80–89 val, 90–99 test), to `data/split/{train,val,test}/`.
  - `06_train_tokenizer.py`: BPE vocab 32768 trained on train only, to `data/tok/tokenizer.json`.
  - `07_write_tokens.py`: writes `data/bin/{split}.bin|.idx` and `{split}_fim.bin|.idx`, plus `meta.json`.
- `lm/`: `tokenizer.py` (special tokens, pre-tokenizer), `fim.py`, `model.py`, `data.py`, `train.py`.
- `evals/`: `benchmarks.py` (loaders, cached to `data/benchmarks/`), `common.py` (ckpt/tokenizer loading, `generate_text` with stop strings, `pass_at_k`), `ppl.py`, `execution.py`, `humaneval.py`, `mbpp.py`, `fim_infill.py`, `sample.py`.
  - It's named `evals`, not `eval`, so it doesn't shadow the builtin.
  - Every harness writes `<out>.json` (summary) + `<out>.samples.jsonl` (default `runs/eval/`). `--sanity` (humaneval/mbpp/fim_infill) scores canonical vs empty solutions without a model.
- `kaggle/`: `build.py` **generates** `train_30m.ipynb`, `train_125m.ipynb`, `eval.ipynb`. With `--user`, it also stages push-ready dataset/kernel folders in `dist/kaggle/`. See `kaggle/README.md`.
- `tests/`: pytest (43 tests; dry-run-data tests skip if `data_dry/bin` is missing).
- Gitignored data dirs:
  - `data/` for the real pipeline;
  - `data_dry/` for the dry run;
  - `checkpoints/`.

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
# real run: same, starting with 01_fetch_meta + 02_fetch_content and no --data-root
# evals (any checkpoint written by lm.train):
python -m evals.ppl --ckpt CK --bin-dir data/bin [--split test] [--fim]
python -m evals.humaneval --ckpt CK --bin-dir data/bin   # also evals.mbpp, evals.fim_infill --kind single|multi|random_light, evals.sample
python -m evals.humaneval --sanity                       # no model: canonical -> 100%, empty -> 0%
python kaggle/build.py [--user KAGGLE_USER]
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
- `HF_TOKEN`: the HF account must accept the terms at hf.co/datasets/bigcode/the-stack-v2-dedup.
- AWS: **not used**. 02 reads `s3://softwareheritage/content/` anonymously (unsigned). The AWS keys were removed from the User env on 2026-11-23. Only set them again if `fetch.s3_unsigned` is turned off.
- `KAGGLE_API_TOKEN`: new-style Kaggle token (set as a Windows User env var via `setx`; kaggle CLI 2.x picks it up, no `kaggle.json` needed). Account: `gabrielmoskussolis`.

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
  - AWS keys are valid (STS OK), but **signed** S3 GETs from IAM user `swh-reader` are AccessDenied (its IAM policy). **Unsigned** GETs work (bucket is public-read), so 02 now uses unsigned requests (`fetch.s3_unsigned: true`). AWS creds are no longer needed; the AWS env vars were removed 2026-11-23.
  - **Kaggle:** `KAGGLE_API_TOKEN` set (User env); `kaggle datasets list -m` authenticates as `gabrielmoskussolis` (2026-11-23).

In progress 2026-11-23 (real pipeline):
- **01_fetch_meta** started 14:28 (`logs/01_fetch_meta.log`). The HF download runs at about 1.1 MB/s, so each 1.44 GB parquet takes **~22 min**. The 20 GB target needs 3 of the 6 files.
  - meta_00000 (train-00001): 1,705,365 rows, 7.97 GB of content, done 14:50 (21.7 min).
  - Expect meta_00001 ~15:12 and meta_00002 (trimmed to target) ~15:33.
- **02 fixes** before launch:
  - unsigned S3 (above);
  - writes one raw shard per `shard_rows` (100k) meta rows, `raw_{meta}_{chunk}.parquet`, so memory stays bounded and resume is per chunk;
  - refuses to write a shard if more than `max_err_frac` (20%) of fetches fail, instead of silently writing an empty "done" shard;
  - only reads meta shards recorded in `meta/_state.json`, so it's safe to run alongside 01.
  - 01 now writes meta shards atomically.
  - Smoke test: 50/50 blobs OK.
- **Paused 15:20** (wifi switch): both stopped. Saved so far:
  - raw chunks `raw_00000_0000`–`0003` (400k docs);
  - meta shard 0;
  - a 1.34/1.44 GB `.incomplete` download of the second parquet in `data/hf_cache`.
  - Resume with the commands in the checklist.
- **Resumed 15:21** on a new network. 02 picked up at chunk `0004`.
  - 01 did **not** reuse the `.incomplete`: it restarted the parquet download, and I deleted the orphaned partial file.
  - The new network does HF at ~4.5 MB/s (vs 1.1), so a parquet takes ~5 min now.
- **01 reached its target at 15:25:** 4,276,093 rows, 20.00 GB.
  - meta_00001 is train-00000, 1,703,832 rows; meta_00002 is train-00003, 866,895 rows (trimmed).
  - Bug: it landed 252 B under target, so 01 kept downloading the remaining parquets to keep 1 row each (meta_00003+, harmless).
  - Fixed in code: stop within `max_bytes` of target. The running process predates the fix.
- **02 on the new network:** ~300–640 docs/s, so ~3–5 min per chunk. 5 chunks were done by 15:28. NoSuchKey runs about 1 in 100k.
- **01 DONE 15:29:35:** `done: 4276094 rows, 20.00 GB in 5 shards`. meta_00003 and meta_00004 are the 1-row overshoot shards. `data/hf_cache` is empty.
- **STOPPED 15:33 (PC shutdown).** 02 was stopped cleanly. 6 raw chunks are complete (`raw_00000_0000`–`0005`, ~600k docs) and no `.tmp` is left.
  - **Next session:** in Git Bash from the project root, `bash pipeline/run_fetch.sh >> logs/02_fetch_content.log 2>&1 &`. It resumes at `raw_00000_0006`.
  - Remaining: ~38 chunks, ~3.7M docs, ~2–3.5 h. 01 is done, so don't rerun it.
- (superseded) State at 15:31:
  - 02 is on `raw_00000_0005`: 5 of ~44 chunks done, ~500k of 4.28M docs.
  - `run_fetch.sh` will pass over meta shards 1–4 after shard 0, then exit 0 with `run_fetch: 01 done and all 5 meta shards fetched`.
  - ETA ~17:30–19:00.
  - **On return:** `tail logs/02_fetch_content.log`. If it shows `run_fetch: ... fetched`, go to 03.
    - If the process died, rerun `bash pipeline/run_fetch.sh >> logs/02_fetch_content.log 2>&1 &`. 01 is done, so it won't run again.
    - Expect ~43 raw chunks, ~4.28M docs. Sanity: `ls data/raw | wc -l`.
- **02_fetch_content** started 14:55 via `bash pipeline/run_fetch.sh` (`logs/02_fetch_content.log`), at **~345 docs/s** with 64 workers, so ~5 min per 100k chunk. Estimated ~4.3M docs total, **~3.5 h**, done around 18:30.

## Resume checklist (what's left, in order)
1. ~~Credentials~~: all done (HF, Kaggle; AWS not needed).
2. **Full pipeline**: 01 is done. 02 is running (see "In progress").
   - **To check or resume:** `ls data/raw | wc -l`, `tail logs/02_fetch_content.log`, `cat data/meta/_state.json`.
   - If either was killed (e.g. the session closed), rerun both from Git Bash in the project root. Both resume:
     - `.venv/Scripts/python.exe -m pipeline.01_fetch_meta >> logs/01_fetch_meta.log 2>&1 &`
     - `bash pipeline/run_fetch.sh >> logs/02_fetch_content.log 2>&1 &`
   - `run_fetch.sh` exits when 01 has logged `done:` and all meta shards are fetched. If 01 died without logging `done:`, it waits forever: restart 01.
   - Then 03 → 07 with no `--data-root`. Record the reports here.
3. **Upload to Kaggle**: `python kaggle/build.py --user U`, then `kaggle datasets create -p dist/kaggle/src` and `-p data/bin`. See `kaggle/README.md`.
4. **30M run** (`pycodelm-train-30m`), then the eval notebook on it. Then the **125M FIM run** (`-s1`, `-s2`, … pushed one after another; ~22 GPU-h estimated at 25% MFU). Then the final eval with `FINAL_REPORT = True`: test bpb + HumanEval/MBPP/FIM report.

## Gotchas
- Env vars set via Windows settings only reach processes started *after* the parent app (VS Code / Windows Terminal) restarts. If a session doesn't see them, load them in Git Bash: `export HF_TOKEN="$(powershell -NoProfile -c "[Environment]::GetEnvironmentVariable('HF_TOKEN','User')" | tr -d '\r')"` (same for `KAGGLE_API_TOKEN`).
- Run 02_fetch_content (hours) in the background, via `pipeline/run_fetch.sh`. It's resumable if interrupted (loses at most the current 100k chunk).
- Background jobs started from a Claude Code session die when that session or terminal closes. Rerun them using the resume commands above.
- HF parquet downloads go into `data/hf_cache` in bursts (xet chunks). A stalled-looking `.incomplete` file isn't necessarily stuck: measure over ~1 min. A killed download is **not** resumed: it restarts under a new `.incomplete` name. Delete the old one.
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
- FIM-single "empty" pass rate is 2.6%, not 0%. A few removed lines are redundant. That's expected.
