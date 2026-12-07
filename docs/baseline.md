# Baseline: gem5 RISC-V O3 configuration

## Simulator
| Item | Value |
|---|---|
| gem5 | v26.0.0.0 (`git describe --tags`), commit `fed0e07e930fecf1e73dce94dd44e69a5bf70c46` + our commits on branch `ece401-project` |
| Build | `scons build/RISCV/gem5.opt`, compiled Nov 18 2026 (first build), rebuilt Dec 2 2026 with our predictors |
| Host | Laptop running Ubuntu under WSL; gem5 built and run inside WSL |
| Mode | syscall-emulation (SE), static RV64 Linux binaries (`riscv64-linux-gnu-gcc -O2 -static`) |
| Smoke test | `configs/learning_gem5/part1/simple-riscv.py` printed "Hello world!" (output saved in `docs/evidence/`) |

## CPU (from `out/*/config.ini`, plus gem5 defaults in `src/cpu/o3/BaseO3CPU.py`)
| Item | Value |
|---|---|
| Model | `RiscvO3CPU` (out-of-order), single core, single thread, 2 GHz |
| ISA | RISC-V (RV64GC; gem5 also reports the vector extension enabled, VLEN=256) |
| Widths | fetch 8, decode 8, rename 8, dispatch 8, issue 8, writeback 8, commit 8 |
| Buffers | ROB 192 entries, 256 physical integer registers, LQ 32, SQ 32, fetch buffer 64 B |
| Functional units | gem5 default pool (6 integer ALUs, 2 int mult/div, 4 FP ALUs, 4 memory R/W ports), source defaults, not changed by us |
| Front end | conventional (not the decoupled/FTQ front end); `instShiftAmt = 1` because RV64GC PCs are 2-byte aligned |

## Memory hierarchy (our `configs/run_bpred.py`, identical for every run)
| Level | Config |
|---|---|
| L1 I-cache | 32 KiB, 4-way, 2-cycle tag/data/response |
| L1 D-cache | 32 KiB, 4-way, 2-cycle, 8 MSHRs |
| L2 | 512 KiB, 8-way, 12-cycle, 20 MSHRs, shared (L2XBar) |
| Memory | DDR3-1600 8x8, 512 MiB range |

## Branch-prediction machinery that already existed (reused, not our work)
* `BranchPredictor` (`BPredUnit`) front-end unit with BTB (4096 entries, `SimpleBTB`), return-address stack (16 entries), `SimpleIndirectPredictor` (256 sets x 2 ways).
* Conditional direction predictors on the `ConditionalPredictor` interface: `TournamentBP` (the predictor the unmodified O3 CPU uses; our runs replace it and it is not compared), `BiModeBP` (our secondary baseline predictor), TAGE family, and `MultiperspectivePerceptron*` (a modern, much more complex perceptron-family predictor, **not** the classic design, and **not used or counted** as our contribution).
* A `GshareBP` also exists in the tree but still derives from the legacy `BPredUnit` interface and is not a drop-in `conditionalBranchPred`; we therefore wrote a clean `GshareCondBP`, which is our primary baseline predictor (the one used in the paper).

## Added by us (original work)
`PerceptronBP` (classic Jimenez & Lin perceptron), `GshareCondBP` (paper's baseline), configuration/experiment scripts, workloads, tests. See `README.md` "What is original vs reused".

## Predictor sizing used for equal-budget comparison (4 KB example)
| Predictor | Configuration | Storage |
|---|---|---|
| gshare | 16384 x 2-bit counters, 14-bit history | 4096 B |
| bi-mode | direction tables 2 x 4096 + choice table 8192, all 2-bit | 4096 B |
| perceptron | 141 perceptrons x (28+1) weights x 8 bits, theta = 68 | 4089 B |
