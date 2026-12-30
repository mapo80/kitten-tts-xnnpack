#!/bin/sh
# Run from the repository root in the pinned Python environment.
set -eu
source_dir=${1:-build/upstream}
weights=${2-}  # optional directory with weights.npz and weights.json
model=build/kitten-it.tflite
python conversion/convert.py "$source_dir" "$model" ${weights:+"$weights"}
python conversion/verify.py "$model" "$source_dir" ${weights:+"$weights"}
if [ -n "$weights" ]; then python tests/size.py "$model"; fi
python conversion/package.py "$source_dir" "$model" models
if ! cmp models/sha256.json lib/approved.json; then
  echo "This conversion differs from the published build. See README before running." >&2
  exit 1
fi
