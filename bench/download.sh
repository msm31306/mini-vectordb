#!/usr/bin/env bash
# Standard ANN datasets from ann-benchmarks.com (base vectors, queries, ground truth).
set -euo pipefail
cd "$(dirname "$0")/data" 2>/dev/null || { mkdir -p "$(dirname "$0")/data"; cd "$(dirname "$0")/data"; }
for name in sift-128-euclidean glove-100-angular; do
  [ -f "$name.hdf5" ] || curl -fL -o "$name.hdf5" "http://ann-benchmarks.com/$name.hdf5"
done
ls -lh
