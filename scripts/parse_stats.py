#!/usr/bin/env python3
"""Parse one gem5 output directory into a metrics dict / CSV row.

Metrics (all for the *committed* path, conditional direct branches only):
  cond_branches   committed::DirectCond
  cond_mispred    mispredicted::DirectCond              (direction + BTB-miss)
  cond_mispred_pred  mispredictDueToPredictor::DirectCond (direction predictor)
  mispred_rate    cond_mispred / cond_branches * 100   (%)
  mpki            cond_mispred / (insts/1000)
NOTE: gem5's scalar `condIncorrect` counts *every* committed mispredicted
branch of any type, so it is NOT used here.
"""
import re
import sys

LINE = re.compile(r"^(\S+)\s+(\S+)\s*(?:#.*)?$")


def read_stats(path):
    stats = {}
    with open(path) as f:
        for ln in f:
            if ln.startswith("---------- Begin"):
                stats = {}          # keep only the last dump
                continue
            tok = ln.split("#")[0].split()   # pdf-flag rows carry extra columns
            if len(tok) >= 2:
                try:
                    stats[tok[0]] = float(tok[1])
                except ValueError:
                    pass
    return stats


def pick(stats, *suffixes, required=True):
    """First stat whose name ends with one of the suffixes."""
    for suf in suffixes:
        for k, v in stats.items():
            if k.endswith(suf):
                return v
    if required:
        cands = sorted(k for k in stats if suffixes[0].split("::")[0] in k)
        raise KeyError(f"stat {suffixes} not found; similar: {cands[:8]}")
    return 0.0


def metrics(outdir):
    s = read_stats(f"{outdir}/stats.txt")
    insts = pick(s, "commitStats0.numInsts", "committedInsts", "simInsts")
    cycles = pick(s, "cpu.numCycles")
    cond = pick(s, "branchPred.committed_0::DirectCond")
    mis = pick(s, "branchPred.mispredicted_0::DirectCond")
    mis_p = pick(s, "branchPred.mispredictDueToPredictor_0::DirectCond",
                 required=False)
    m = dict(
        insts=insts, cycles=cycles, ipc=insts / cycles, cpi=cycles / insts,
        cond_branches=cond, cond_mispred=mis, cond_mispred_pred=mis_p,
        mispred_rate=100.0 * mis / cond if cond else 0.0,
        mpki=mis / (insts / 1000.0),
        cond_per_kinst=cond / (insts / 1000.0),
        lookups_total=pick(s, "branchPred.condPredicted", required=False),
    )
    for name in ("trainEvents", "trainOnMispredict", "trainOnLowConfidence",
                 "weightSaturations", "lowConfidenceLookups", "avgAbsOutput"):
        m["perc_" + name] = pick(s, "conditionalBranchPred." + name,
                                 required=False)
    return m


if __name__ == "__main__":
    for k, v in metrics(sys.argv[1]).items():
        print(f"{k:24s} {v:.4f}")
