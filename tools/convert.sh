#!/bin/sh
# Run from the repository root in the pinned Python environment.
set -eu
source_dir=${1:-build/upstream}
python conversion/calibrate.py "$source_dir" build/calibration
python conversion/convert.py "$source_dir" build/calibration
python conversion/verify.py build/calibration/kitten-it.tflite
python tests/size.py build/calibration/kitten-it.tflite
python conversion/package.py "$source_dir" build/calibration models
if ! cmp models/sha256.json lib/approved.json; then
  echo "This conversion differs from the published build. See README before running." >&2
  exit 1
fi
