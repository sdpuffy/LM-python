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
while true; do
  done_before=0; meta_done && done_before=1
  n=$(n_meta)
  if [ "$n" != "$last" ]; then
    echo "$(date +%T) run_fetch: running 02 over $n ready meta shard(s)"
    $PY -m pipeline.02_fetch_content; rc=$?
    if [ "$rc" != 0 ]; then echo "$(date +%T) run_fetch: 02 FAILED (exit $rc)"; exit 1; fi
    last=$n
    continue  # re-check: 01 may have finished another shard meanwhile
  fi
  if [ "$done_before" = 1 ]; then
    echo "$(date +%T) run_fetch: 01 done and all $n meta shards fetched"
    exit 0
  fi
  sleep 60
done
