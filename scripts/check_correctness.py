#!/usr/bin/env python3
"""Functional check: the simulated program's output must equal the native
reference (workloads/expected_native.txt) -- a branch predictor may only
change timing, never architectural results.

  check_correctness.py <outdir> <program> [args...]
Exit 0 = output matches the native run of the same program+args.
"""
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
outdir, prog, args = sys.argv[1], sys.argv[2], sys.argv[3:]
native = os.path.join(ROOT, "workloads/bin/native", prog)
want = subprocess.run([native, *args], capture_output=True, text=True).stdout
try:
    got = open(os.path.join(outdir, "workload.out")).read()
except OSError:
    print("no workload.out in", outdir)
    sys.exit(2)
if got.strip() == want.strip():
    print("OK  ", prog, *args)
    sys.exit(0)
print("MISMATCH", prog, *args, "\n want:", want, "\n got: ", got)
sys.exit(1)
