#!/bin/bash
# Run anything that opens a browser (shot.js, phone_check.js, the picture exam) in one of two shared slots, so that
# software rendering does not starve itself. Usage: tools/look.sh node tools/shot.js ...
# Waiting counts against your command's time limit, so run long ones in the background. Take many pictures per browser.
while :; do
  for slot in 1 2; do
    exec 9>"/tmp/kindling-look-$slot"
    if flock -n 9; then "$@" 9>&-; exit $?; fi
  done
  sleep 2
done
