#!/usr/bin/env python3
"""Targeted functional tests for the perceptron/gshare predictors in gem5.

  python3 tests/gem5_functional/run_tests.py --gem5-dir ~/ece401-gem5/gem5 [-j 4]

Groups
  A  stand-alone algorithm unit tests (g++)
  B  correctness: for 4 workloads x 3 predictors, the simulated program's
     output must equal the native run (a predictor may only change timing)
  C  statistics invariants of PerceptronBP
  D  behavioural tests of the paper's claims
       D1 long history is needed:   corr(d=8)  h=28 beats h=8 by > 3 points
       D2 inseparable stays hard:   xor with unconditional branches excluded
            from history: perceptron ~1.5 mispredicts/iter, gshare ~1.0
Exit status 0 iff every test passes.
"""
import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from parse_stats import read_stats, pick, metrics  # noqa: E402

SMALL = {"corr": ["4000", "8"], "xor": ["20000"], "qsort": ["4000"],
         "textscan": ["30000"]}
results = []


def record(name, ok, detail=""):
    results.append((name, ok, detail))
    print(("PASS  " if ok else "FAIL  ") + name + (f"   [{detail}]" if detail else ""),
          flush=True)


def run_gem5(args, outdir, bp, prog, prog_args, extra=()):
    os.makedirs(outdir, exist_ok=True)
    cmd = [os.path.join(args.gem5_dir, "build/RISCV/gem5.opt"), "-d", outdir,
           os.path.join(ROOT, "configs/run_bpred.py"), "--bp", bp,
           "--budget-kb", "4", "--hist", "28", *extra,
           "--binary", os.path.join(ROOT, "workloads/bin/riscv", prog),
           "--args", *prog_args]
    with open(os.path.join(outdir, "gem5.log"), "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    return rc


def output_matches(outdir, prog, prog_args):
    native = os.path.join(ROOT, "workloads/bin/native", prog)
    want = subprocess.run([native, *prog_args], capture_output=True,
                          text=True).stdout.strip()
    try:
        got = open(os.path.join(outdir, "workload.out")).read().strip()
    except OSError:
        return False
    return got == want


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gem5-dir", required=True)
    ap.add_argument("--out", default="/tmp/ece401_functional")
    ap.add_argument("-j", type=int, default=4)
    args = ap.parse_args()

    # ---- A: unit tests
    ut = os.path.join(ROOT, "tests/perceptron_unit")
    exe = os.path.join(args.out, "unit_test")
    os.makedirs(args.out, exist_ok=True)
    cc = subprocess.run(["g++", "-std=c++17", "-O2", "-I",
                         os.path.join(ROOT, "gem5_overlay/src/cpu/pred"),
                         os.path.join(ut, "test_perceptron_core.cpp"),
                         "-o", exe], capture_output=True, text=True)
    if cc.returncode == 0:
        r = subprocess.run([exe], capture_output=True, text=True)
        record("A  algorithm unit tests", r.returncode == 0 and
               "ALL PERCEPTRON CORE TESTS PASSED" in r.stdout)
    else:
        record("A  algorithm unit tests", False, "compile error")

    # ---- launch all gem5 runs in parallel
    jobs = {}
    for prog, pa in SMALL.items():
        for bp in ("perceptron", "gshare", "bimode"):
            jobs[("B", prog, bp)] = (bp, prog, pa, ())
    jobs[("D1", "corr", "h28")] = ("perceptron", "corr", ["20000", "8"],
                                   ("--hist", "28"))
    jobs[("D1", "corr", "h8")] = ("perceptron", "corr", ["20000", "8"],
                                  ("--hist", "8"))
    jobs[("D2", "xor", "perceptron")] = ("perceptron", "xor", ["40000"],
                                         ("--no-uncond-hist",))
    jobs[("D2", "xor", "gshare")] = ("gshare", "xor", ["40000"],
                                     ("--no-uncond-hist",))

    def go(item):
        key, (bp, prog, pa, extra) = item
        od = os.path.join(args.out, "_".join(key))
        # later --hist overrides the earlier default one
        return key, od, run_gem5(args, od, bp, prog, pa, extra)

    with ThreadPoolExecutor(args.j) as ex:
        done = {k: (od, rc) for k, od, rc in ex.map(go, jobs.items())}

    # ---- B: output equals native
    for (g, prog, bp), (od, rc) in done.items():
        if g != "B":
            continue
        ok = rc == 0 and output_matches(od, prog, SMALL[prog])
        record(f"B  output == native: {prog:8s} with {bp}", ok,
               "" if ok else f"rc={rc}")

    # ---- C: statistics invariants on the perceptron corr run
    od, rc = done[("B", "corr", "perceptron")]
    try:
        s = read_stats(os.path.join(od, "stats.txt"))
        m = metrics(od)
        te = pick(s, "conditionalBranchPred.trainEvents")
        tm = pick(s, "conditionalBranchPred.trainOnMispredict")
        tl = pick(s, "conditionalBranchPred.trainOnLowConfidence")
        lk = pick(s, "conditionalBranchPred.lookups")
        lc = pick(s, "conditionalBranchPred.lowConfidenceLookups")
        cp = pick(s, "branchPred.condPredicted")
        aa = pick(s, "conditionalBranchPred.avgAbsOutput")
        record("C1 trainEvents == trainOnMispredict + trainOnLowConfidence",
               abs(te - (tm + tl)) < 0.5, f"{te:.0f} vs {tm+tl:.0f}")
        record("C2 predictor lookups == BPredUnit condPredicted",
               abs(lk - cp) < 0.5, f"{lk:.0f} vs {cp:.0f}")
        record("C3 lookups >= committed conditional branches",
               lk >= m["cond_branches"], f"{lk:.0f} >= {m['cond_branches']:.0f}")
        record("C4 trainOnMispredict within 2% of committed cond mispredicts",
               abs(tm - m["cond_mispred"]) <= 0.02 * max(1, m["cond_mispred"]),
               f"{tm:.0f} vs {m['cond_mispred']:.0f}")
        record("C5 lowConfidenceLookups <= lookups and avg|y| > 0",
               lc <= lk and aa > 0, f"avg|y|={aa:.1f}")
    except (KeyError, OSError) as e:
        record("C  statistics invariants", False, str(e)[:120])

    # ---- D1: long history is the mechanism
    try:
        a = metrics(done[("D1", "corr", "h28")][0])["mispred_rate"]
        b = metrics(done[("D1", "corr", "h8")][0])["mispred_rate"]
        record("D1 corr(d=8): perceptron h=28 beats h=8 by > 3 points",
               b - a > 3.0, f"h8={b:.2f}%  h28={a:.2f}%")
    except (KeyError, OSError) as e:
        record("D1 long-history test", False, str(e)[:120])

    # ---- D2: inseparable function stays hard without path bits in history
    try:
        n = 40000.0
        pm = metrics(done[("D2", "xor", "perceptron")][0])["cond_mispred"] / n
        gm = metrics(done[("D2", "xor", "gshare")][0])["cond_mispred"] / n
        record("D2 xor (no uncond bits): perceptron >= 1.4 mispredicts/iter",
               pm >= 1.4, f"{pm:.3f}")
        record("D2 xor (no uncond bits): gshare <= 1.1 mispredicts/iter",
               gm <= 1.1, f"{gm:.3f}")
    except (KeyError, OSError) as e:
        record("D2 inseparable test", False, str(e)[:120])

    bad = [r for r in results if not r[1]]
    print(f"\n{len(results)-len(bad)}/{len(results)} tests passed")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
