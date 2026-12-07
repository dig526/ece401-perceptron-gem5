"""O3 RISC-V with a selectable conditional branch predictor.

The CPU, caches and memory are the same for every predictor; only the
conditional predictor and its size (--budget-kb) change.

    ./build/RISCV/gem5.opt -d out/NAME configs/ece401/run_bpred.py \
        --bp perceptron --budget-kb 4 --hist 28 \
        --binary workloads/bin/riscv/corr --args 40000 8
"""

import argparse
import math
import os

import m5
from m5.objects import *


class L1I(Cache):
    size = "32KiB"
    assoc = 4
    tag_latency = 2
    data_latency = 2
    response_latency = 2
    mshrs = 4
    tgts_per_mshr = 20


class L1D(Cache):
    size = "32KiB"
    assoc = 4
    tag_latency = 2
    data_latency = 2
    response_latency = 2
    mshrs = 8
    tgts_per_mshr = 20


class L2(Cache):
    size = "512KiB"
    assoc = 8
    tag_latency = 12
    data_latency = 12
    response_latency = 12
    mshrs = 20
    tgts_per_mshr = 12


def pow2_floor(x):
    return 1 << int(math.floor(math.log2(x)))


def perceptron_weight_bits(theta):
    """Paper: one sign bit + ceil(log2(theta)) magnitude bits."""
    return 1 + int(math.ceil(math.log2(theta)))


def make_conditional_predictor(
    name, budget_kb, hist, uncond_in_hist=True, gshare_hist=0
):
    """Return (SimObject, description, storage_bits)."""
    bits = int(budget_kb * 8 * 1024)
    if name == "perceptron":
        # as many perceptrons as fit: each has (hist+1) weights of wbits bits
        theta = int(1.93 * hist + 14)
        wbits = perceptron_weight_bits(theta)
        n = bits // ((hist + 1) * wbits)
        p = PerceptronBP(
            numPerceptrons=n,
            historyLength=hist,
            weightBits=wbits,
            threshold=theta,
            uncondInHistory=uncond_in_hist,
        )
        return p, f"perceptron n={n} h={hist} w={wbits}b theta={theta}", (
            n * (hist + 1) * wbits
        )
    if name == "gshare":
        # largest power-of-two table of 2-bit counters within the budget
        n = pow2_floor(bits // 2)
        return (
            GshareCondBP(
                numEntries=n,
                counterBits=2,
                historyBits=gshare_hist,
                uncondInHistory=uncond_in_hist,
            ),
            f"gshare entries={n} (2b) hist={gshare_hist or int(math.log2(n))}",
            n * 2,
        )
    if name == "bimode":
        # 2 direction tables of N + choice table of 2N, all 2-bit counters:
        # total = 8N bits.
        n = pow2_floor(bits // 8)
        return (
            BiModeBP(
                globalPredictorSize=n,
                choicePredictorSize=2 * n,
                globalCtrBits=2,
                choiceCtrBits=2,
            ),
            f"bimode global={n}x2 choice={2*n}",
            8 * n,
        )
    raise SystemExit(f"unknown predictor {name}")


ap = argparse.ArgumentParser()
ap.add_argument(
    "--bp",
    default="bimode",
    choices=["perceptron", "gshare", "bimode"],
)
ap.add_argument("--budget-kb", type=float, default=4.0)
ap.add_argument("--hist", type=int, default=28, help="perceptron history")
ap.add_argument(
    "--no-uncond-hist",
    action="store_true",
    help="perceptron/gshare: do NOT shift unconditional branches into history",
)
ap.add_argument(
    "--gshare-hist", type=int, default=0, help="gshare history bits (0=log2 N)"
)
ap.add_argument("--binary", required=True)
ap.add_argument("--args", nargs="*", default=[])
ap.add_argument("--max-insts", type=int, default=0, help="0 = run to exit")
opts = ap.parse_args()

system = System()
system.clk_domain = SrcClockDomain(clock="2GHz", voltage_domain=VoltageDomain())
system.mem_mode = "timing"
system.mem_ranges = [AddrRange("512MiB")]

system.cpu = RiscvO3CPU()
cbp, desc, storage_bits = make_conditional_predictor(
    opts.bp,
    opts.budget_kb,
    opts.hist,
    uncond_in_hist=not opts.no_uncond_hist,
    gshare_hist=opts.gshare_hist,
)
system.cpu.branchPred = BranchPredictor(
    conditionalBranchPred=cbp, instShiftAmt=1  # RV64GC: 2-byte aligned PCs
)
print(
    f"[ece401] predictor: {desc}; storage = {storage_bits/8:.0f} B; "
    f"uncond-in-history={not opts.no_uncond_hist}"
)

system.cpu.icache = L1I()
system.cpu.dcache = L1D()
system.cpu.icache.cpu_side = system.cpu.icache_port
system.cpu.dcache.cpu_side = system.cpu.dcache_port
system.l2bus = L2XBar()
system.cpu.icache.mem_side = system.l2bus.cpu_side_ports
system.cpu.dcache.mem_side = system.l2bus.cpu_side_ports
system.l2cache = L2()
system.l2cache.cpu_side = system.l2bus.mem_side_ports
system.membus = SystemXBar()
system.l2cache.mem_side = system.membus.cpu_side_ports

system.cpu.createInterruptController()
system.mem_ctrl = MemCtrl()
system.mem_ctrl.dram = DDR3_1600_8x8()
system.mem_ctrl.dram.range = system.mem_ranges[0]
system.mem_ctrl.port = system.membus.mem_side_ports
system.system_port = system.membus.cpu_side_ports

binary = os.path.abspath(opts.binary)
system.workload = SEWorkload.init_compatible(binary)
process = Process()
process.cmd = [binary] + opts.args
process.output = "workload.out"
system.cpu.workload = process
system.cpu.createThreads()

root = Root(full_system=False, system=system)
m5.instantiate()
print("[ece401] Beginning simulation")
if opts.max_insts:
    system.cpu.scheduleInstStop(0, opts.max_insts, "max insts reached")
ev = m5.simulate()
print(f"[ece401] Exiting @ tick {m5.curTick()}: {ev.getCause()}")
