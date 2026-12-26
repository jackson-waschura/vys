#!/bin/bash
# Run a memory-hungry command (any whole-planet run) in one of two shared slots, waiting for a free one.
# Usage: tools/heavy.sh nice .venv/bin/python tools/play.py ...
# Waiting counts against your command's time limit, so run it in the background.
while :; do
  for slot in 1 2; do
    exec 9>"/tmp/kindling-heavy-$slot"
    if flock -n 9; then "$@" 9>&-; exit $?; fi
  done
  sleep 3
done
