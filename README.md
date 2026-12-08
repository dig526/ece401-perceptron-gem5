# ECE 401 Fall 2026: Perceptron branch prediction in gem5 (RISC-V)

Re-implementation of the perceptron branch predictor from Jimenez and Lin,
"Dynamic Branch Prediction with Perceptrons" (HPCA 2001), in gem5 v26.0.0.0
for RISC-V. It is compared with gshare and gem5's bi-mode predictor.

Team: Dixit Gurung, Netaji Meka, Aaron Keyser.

## Layout
```
gem5_overlay/   predictor sources and the patch that registers them in gem5
configs/        gem5 run script (run_bpred.py)
workloads/      corr, xor, qsort, textscan (C) and a Makefile
scripts/        install, experiment runner, stats parser, plots, demo
tests/          unit tests (g++) and functional tests (run in gem5)
results/        results.csv (150 runs) and figures
docs/           paper review, baseline description
```

## Setup
Ubuntu or WSL. Paths used below:
```bash
export REPO=~/ece401-perceptron
export GEM5=~/ece401-gem5/gem5
```

## 1. Install
Packages and gem5:
```bash
sudo apt install build-essential git m4 scons zlib1g zlib1g-dev libprotobuf-dev \
     protobuf-compiler libprotoc-dev libgoogle-perftools-dev python3-dev \
     libboost-all-dev pkg-config gcc-riscv64-linux-gnu python3-matplotlib
mkdir -p ~/ece401-gem5 && cd ~/ece401-gem5
git clone https://github.com/gem5/gem5.git
cd gem5 && git checkout v26.0.0.0 -b ece401-project
scons build/RISCV/gem5.opt -j$(nproc)
```
Add the predictors and rebuild:
```bash
$REPO/scripts/install_into_gem5.sh $GEM5
cd $GEM5 && scons build/RISCV/gem5.opt -j$(nproc)
```
Build the workloads:
```bash
cd $REPO/workloads && make riscv native
```

## 2. Tests
Unit tests (no gem5):
```bash
cd $REPO/tests/perceptron_unit
g++ -std=c++17 -O2 -Wall -I../../gem5_overlay/src/cpu/pred test_perceptron_core.cpp -o t && ./t
```
Functional tests in gem5 (21 checks, about 5 minutes, ends with `21/21 tests passed`):
```bash
python3 $REPO/tests/gem5_functional/run_tests.py --gem5-dir $GEM5 -j 4
```

## 3. Run one simulation
```bash
cd $GEM5
./build/RISCV/gem5.opt -d out/test configs/ece401/run_bpred.py \
    --bp perceptron --budget-kb 4 --hist 28 \
    --binary $REPO/workloads/bin/riscv/corr --args 40000 8
python3 $REPO/scripts/parse_stats.py out/test
```
Options of `configs/ece401/run_bpred.py`:

| Option | Meaning |
|---|---|
| `--bp` | `perceptron`, `gshare` or `bimode` |
| `--budget-kb` | predictor storage in KB (default 4) |
| `--hist` | perceptron history bits (default 28) |
| `--no-uncond-hist` | leave unconditional branches out of the history |
| `--gshare-hist` | gshare history bits (0 = log2 of the table size) |
| `--max-insts` | stop after this many instructions (0 = run to exit) |
| `--binary`, `--args` | workload binary and its arguments |

## 4. Regenerate the results
```bash
cd $REPO
python3 scripts/run_experiments.py --gem5-dir $GEM5 --tier quick  -j 4   # 4 KB comparison
python3 scripts/run_experiments.py --gem5-dir $GEM5 --tier ablate -j 4   # history ablations
python3 scripts/run_experiments.py --gem5-dir $GEM5 --tier full   -j 4   # all 150 runs, about 15 min
python3 scripts/plot_results.py                                          # results/figures/*.png
```
Per-run output goes to `results/runs/` (not committed). The summary is written to
`results/results.csv`.

## 5. Demo
```bash
bash scripts/demo_short.sh
```
Runs `corr` (8 filler branches) at 4 KB with gshare, perceptron h=8 and perceptron
h=28, and prints mispredict rate, MPKI and IPC.
