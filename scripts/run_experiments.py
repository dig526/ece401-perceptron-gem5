#!/usr/bin/env python3
"""Run the full matrix of (workload x predictor x budget x history).

  python3 scripts/run_experiments.py --gem5-dir ~/ece401-gem5/gem5 \
          --tier quick -j 4

Tiers:
  quick  : 4 KB headline comparison, all workloads (perceptron h=28)
  ablate : history-policy ablations @4KB: perceptron/gshare with unconditional
           branches excluded from history ("nouh"), gshare history sweep ("gh8"..)
  full   : quick + ablate + budget sweep (1..16 KB) + perceptron history sweep
Skips runs whose stats.txt already exists (re-run is incremental).
Writes results/results.csv.
"""
import argparse
import csv
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
from parse_stats import metrics  # noqa: E402

# (label, binary, args). corr needs ~2*dist+2 global-history bits to see A
# from B (filler branch + loop back-edge per step), so with gshare@4KB
# (14 history bits) and perceptron h=28 / h=62:
#   d4 -> ~10 bits (both can), d8 -> ~18 (perceptron only), d24 -> ~50 (needs h=62)
WORKLOADS = [
    ("corr_d4", "corr", ["40000", "4"]),
    ("corr_d8", "corr", ["40000", "8"]),
    ("corr_d24", "corr", ["20000", "24"]),
    ("xor", "xor", ["150000"]),               # linearly inseparable
    ("qsort", "qsort", ["40000"]),
    ("textscan", "textscan", ["300000"]),
]
KB = [1, 2, 4, 8, 16]
HISTS = [8, 12, 20, 28, 40, 62]


def jobs(tier):
    """Each job: (workload, bp, budget_kb, hist, variant)."""
    out = []

    def quick():
        for w in WORKLOADS:
            for bp in ("bimode", "gshare"):
                out.append((w, bp, 4, 0, ""))
            out.append((w, "perceptron", 4, 28, ""))

    def ablate():
        for w in WORKLOADS:
            out.append((w, "perceptron", 4, 28, "nouh"))
            out.append((w, "gshare", 4, 0, "nouh"))
            for gh in (8, 10, 12):
                out.append((w, "gshare", 4, 0, f"gh{gh}"))

    def sweeps():
        for w in WORKLOADS:
            for kb in KB:
                if kb == 4:
                    continue
                for bp in ("bimode", "gshare"):
                    out.append((w, bp, kb, 0, ""))
                out.append((w, "perceptron", kb, 28, ""))
            for h in HISTS:
                if h != 28:
                    out.append((w, "perceptron", 4, h, ""))

    if tier in ("quick", "full"):
        quick()
    if tier in ("ablate", "full"):
        ablate()
    if tier == "full":
        sweeps()
    return out


def outdir_of(root, job):
    w, bp, kb, h, var = job
    tag = f"{bp}_{kb}KB" + (f"_h{h}" if bp == "perceptron" else "")
    if var:
        tag += f"_{var}"
    return os.path.join(root, w[0], tag)


def run_one(args, job):
    w, bp, kb, h, var = job
    d = outdir_of(args.out, job)
    if os.path.exists(os.path.join(d, "stats.txt")) and not args.force:
        return d, 0
    os.makedirs(d, exist_ok=True)
    cmd = [os.path.join(args.gem5_dir, "build/RISCV/gem5.opt"), "-d", d,
           os.path.join(ROOT, "configs/run_bpred.py"),
           "--bp", bp, "--budget-kb", str(kb), "--hist", str(h or 28),
           ]
    if var == "nouh":
        cmd.append("--no-uncond-hist")
    if var.startswith("gh"):
        cmd += ["--gshare-hist", var[2:]]
    cmd += ["--binary", os.path.join(ROOT, "workloads/bin/riscv", w[1]),
            "--args", *w[2]]
    with open(os.path.join(d, "gem5.log"), "w") as log:
        rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT)
    return d, rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gem5-dir", required=True)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/runs"))
    ap.add_argument("--tier", choices=["quick", "ablate", "full"], default="quick")
    ap.add_argument("-j", type=int, default=2)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--csv", default=os.path.join(ROOT, "results/results.csv"))
    args = ap.parse_args()

    js = jobs(args.tier)
    print(f"{len(js)} runs, {args.j} parallel")
    with ThreadPoolExecutor(args.j) as ex:
        futs = [(j, ex.submit(run_one, args, j)) for j in js]
        for j, f in futs:
            d, rc = f.result()
            print(("ok   " if rc == 0 else f"FAIL({rc}) ") + d, flush=True)

    ok_checker = os.path.join(HERE, "check_correctness.py")
    rows = []
    for job in js:
        w, bp, kb, h, var = job
        d = outdir_of(args.out, job)
        try:
            m = metrics(d)
        except (OSError, KeyError) as e:
            print("skip", d, e)
            continue
        chk = subprocess.call([sys.executable, ok_checker, d, w[1], *w[2]],
                              stdout=subprocess.DEVNULL)
        rows.append(dict(workload=w[0], bp=bp, budget_kb=kb, variant=var,
                         hist=h if bp == "perceptron" else "",
                         output_ok=int(chk == 0), **m))
    if rows:
        os.makedirs(os.path.dirname(args.csv), exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            wr.writeheader()
            wr.writerows(rows)
        print("wrote", args.csv)


if __name__ == "__main__":
    main()
