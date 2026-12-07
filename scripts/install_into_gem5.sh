#!/usr/bin/env bash
# Copy the new predictor sources into a gem5 v26.0.0.0 tree and register them.
#   scripts/install_into_gem5.sh ~/ece401-gem5/gem5
set -euo pipefail
G5="${1:?usage: $0 <gem5-dir>}"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
cp -v "$HERE"/gem5_overlay/src/cpu/pred/* "$G5/src/cpu/pred/"
mkdir -p "$G5/configs/ece401"
cp -v "$HERE/configs/run_bpred.py" "$G5/configs/ece401/"
cd "$G5"
if grep -q PerceptronBP src/cpu/pred/BranchPredictor.py; then
  echo "BranchPredictor.py already patched; skipping patch"
else
  git apply --check "$HERE/gem5_overlay/patches/register_predictors.patch"
  git apply "$HERE/gem5_overlay/patches/register_predictors.patch"
fi
echo "Now rebuild:  scons build/RISCV/gem5.opt -j\$(nproc)"
