#!/usr/bin/env bash
# Run stage 02 alongside stage 01: re-run 02 whenever 01 has finished new meta shards, and exit
# once 01 is done and 02 has covered every shard. Safe to re-run at any time (both are resumable).
# Run from the project root in Git Bash:
#   bash pipeline/run_fetch.sh > logs/02_fetch_content.log 2>&1 &
set -u
PY=.venv/Scripts/python.exe
META_LOG=logs/01_fetch_meta.log

meta_done() { grep -q "fetch_meta INFO done:" "$META_LOG" 2>/dev/null; }
n_meta() { $PY -c "import json;print(json.load(open('data/meta/_state.json'))['shards'])" 2>/dev/null || echo 0; }

last=-1
fails=0
fail_chunks=-1
MAX_FAILS=5
while true; do
  done_before=0; meta_done && done_before=1
  n=$(n_meta)
  if [ "$n" != "$last" ]; then
    echo "$(date +%T) run_fetch: running 02 over $n ready meta shard(s)"
    # -X faulthandler: dump a native traceback if 02 segfaults (seen intermittently, exit 139).
    $PY -X faulthandler -m pipeline.02_fetch_content; rc=$?
    if [ "$rc" != 0 ]; then
      chunks=$(ls data/raw/raw_*.parquet 2>/dev/null | wc -l)
      # only count failures that made no progress (no new chunk since the last failure)
      if [ "$chunks" != "$fail_chunks" ]; then fails=0; fail_chunks=$chunks; fi
      fails=$((fails + 1))
      echo "$(date +%T) run_fetch: 02 FAILED (exit $rc), consecutive failure $fails/$MAX_FAILS"
      if [ "$fails" -ge "$MAX_FAILS" ]; then exit 1; fi
      sleep 10
      continue  # 02 is resumable per chunk: retry
    fi
    fails=0
    last=$n
    continue  # re-check: 01 may have finished another shard meanwhile
  fi
  if [ "$done_before" = 1 ]; then
    echo "$(date +%T) run_fetch: 01 done and all $n meta shards fetched"
    exit 0
  fi
  sleep 60
done
