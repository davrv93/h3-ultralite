#!/bin/zsh
# Resumable download of every H3 UltraLite component. Safe to re-run: finished parts are skipped,
# partial ones resume from the staged blocks / .part file.
cd "$(dirname "$0")/.."
for s in text clipproj audio vae dit; do
  for try in {1..500}; do
    .venv/bin/python -m h3ul.fetch $s && break
    echo "[$s] retry $try after error ($(date '+%H:%M:%S'))"
    sleep 60
  done
done
echo "ALL DONE $(date)"
