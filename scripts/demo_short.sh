#!/usr/bin/env bash
# Short live demo: reruns gshare vs perceptron on corr_d8 (4 KB) and prints a small table.
#   bash scripts/demo_short.sh
#   GEM5=~/ece401-gem5/gem5 bash scripts/demo_short.sh
set -e
REPO="$(cd "$(dirname "$0")/.." && pwd)"
GEM5="${GEM5:-$HOME/ece401-gem5/gem5}"
OUT="${OUT:-/tmp/ece401_demo}"
BIN="$REPO/workloads/bin/riscv/corr"
ARGS="40000 8"

rm -rf "$OUT"; mkdir -p "$OUT"     # always a fresh run

run() {   # run <name> <predictor> [extra options]
  name=$1; bp=$2; shift 2
  echo ">> running $name ..."
  "$GEM5/build/RISCV/gem5.opt" -d "$OUT/$name" "$REPO/configs/run_bpred.py" \
      --bp "$bp" --budget-kb 4 "$@" --binary "$BIN" --args $ARGS \
      > "$OUT/$name.log" 2>&1
}

run gshare          gshare
run perceptron_h8   perceptron --hist 8
run perceptron_h28  perceptron --hist 28

echo
echo "corr_d8, 4 KB each (lower mispredict rate is better)"
printf "%-20s %12s %10s %8s\n" "predictor" "mispredict %" "MPKI" "IPC"
for n in gshare perceptron_h8 perceptron_h28; do
  python3 "$REPO/scripts/parse_stats.py" "$OUT/$n" | awk -v n="$n" '
    $1=="mispred_rate"{r=$2} $1=="mpki"{m=$2} $1=="ipc"{i=$2}
    END{printf "%-20s %12.2f %10.1f %8.3f\n", n, r, m, i}'
done
