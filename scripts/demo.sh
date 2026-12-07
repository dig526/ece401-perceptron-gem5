#!/usr/bin/env bash
# Live demo: gshare vs perceptron on the corr_d8 program (4 KB each).
# Recorded mispredict rates: gshare 25.13%, perceptron h=8 29.29%, h=28 22.31%.
#
#   bash scripts/demo.sh                 # uses the default paths below
#   GEM5=~/ece401-gem5/gem5 bash scripts/demo.sh

set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
GEM5="${GEM5:-$HOME/ece401-gem5/gem5}"
OUT="${OUT:-/tmp/ece401_demo}"
BIN="$REPO/workloads/bin/riscv/corr"
ARGS="40000 8"            # 40000 iterations, 8 filler branches (needs 18 history bits)

mkdir -p "$OUT"

run() {   # run <name> <predictor> [extra options]
  name=$1; bp=$2; shift 2
  echo "=== $name ==="
  "$GEM5/build/RISCV/gem5.opt" -d "$OUT/$name" "$REPO/configs/run_bpred.py" \
      --bp "$bp" --budget-kb 4 "$@" --binary "$BIN" --args $ARGS \
      > "$OUT/$name.log" 2>&1
  python3 "$REPO/scripts/parse_stats.py" "$OUT/$name"
  echo
}

echo "Program: corr_d8. Lower mispredict rate is better."
echo

run gshare           gshare
run perceptron_h8    perceptron --hist 8      # history too short to see the branch
run perceptron_h28   perceptron --hist 28     # history long enough

echo "Done. Look at mispred_rate: gshare vs perceptron h=8 vs perceptron h=28."
