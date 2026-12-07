#!/usr/bin/env python3
"""Make figures from results/results.csv."""
import csv
import os
import sys
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results/results.csv")
OUT = os.path.join(ROOT, "results/figures")
os.makedirs(OUT, exist_ok=True)

# fixed categorical order: one colour per predictor, same in every figure
COL = {"gshare": "#257de0", "bimode": "#f47230", "perceptron": "#00b894"}
INK, MUTED = "#191919", "#666666"
rows = [r for r in csv.DictReader(open(CSV)) if not r.get("variant")]
for r in rows:
    for k in ("budget_kb", "mispred_rate", "mpki", "ipc", "cpi"):
        r[k] = float(r[k])
    r["hist"] = int(r["hist"]) if r["hist"] else 0


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.spines["left"].set_color("#cccccc")
    ax.spines["bottom"].set_color("#cccccc")
    ax.tick_params(colors=MUTED)
    ax.yaxis.grid(True, color="#eeeeee")
    ax.set_axisbelow(True)


def sel(bp, kb=4, wl=None, h=None):
    out = [r for r in rows if r["bp"] == bp and r["budget_kb"] == kb
           and (wl is None or r["workload"] == wl)
           and (h is None or r["hist"] == h)]
    return out


def bars(metric, ylabel, fname, title):
    wls = list(dict.fromkeys(r["workload"] for r in rows))
    bps = [b for b in ("gshare", "bimode", "perceptron") if sel(b)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    w = 0.8 / len(bps)
    for i, bp in enumerate(bps):
        ys = []
        for wl in wls:
            c = sel(bp, 4, wl, 28 if bp == "perceptron" else None)
            ys.append(c[0][metric] if c else 0)
        xs = [j + (i - (len(bps) - 1) / 2) * w for j in range(len(wls))]
        bs = ax.bar(xs, ys, w * 0.92, label=bp, color=COL[bp])
        for b, y in zip(bs, ys):
            ax.text(b.get_x() + b.get_width() / 2, y, f"{y:.2f}" if y < 10
                    else f"{y:.1f}", ha="center", va="bottom", fontsize=7,
                    color=INK)
    ax.set_xticks(range(len(wls)))
    ax.set_xticklabels(wls, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    style(ax)
    ax.legend(frameon=False, ncol=len(bps))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, fname), dpi=160)
    plt.close(fig)


bars("mispred_rate", "conditional misprediction rate (%)", "fig1_mispred_4KB.png",
     "Conditional-branch misprediction rate at a 4 KB budget (lower is better)")
bars("ipc", "IPC", "fig2_ipc_4KB.png",
     "IPC at a 4 KB budget, O3 RISC-V (higher is better)")

# Budget sweep (analogue of the paper's Fig. 3): arithmetic mean over workloads
kbs = sorted({r["budget_kb"] for r in rows})
if len(kbs) > 1:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for bp in ("gshare", "bimode", "perceptron"):
        ys = []
        for kb in kbs:
            c = sel(bp, kb, None, 28 if bp == "perceptron" else None)
            ys.append(sum(r["mispred_rate"] for r in c) / len(c) if c else None)
        ax.plot(kbs, ys, marker="o", color=COL[bp], label=bp, lw=2)
    ax.set_xscale("log", base=2)
    ax.set_xticks(kbs)
    ax.set_xticklabels([f"{int(k)}KB" for k in kbs])
    ax.set_xlabel("hardware budget", color=INK)
    ax.set_ylabel("mean misprediction rate (%)", color=INK)
    ax.set_title("Misprediction vs. budget (mean over workloads)", loc="left",
                 color=INK, fontsize=11)
    style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig3_budget_sweep.png"), dpi=160)
    plt.close(fig)

# History-length sweep at 4 KB, one line per workload
hs = sorted({r["hist"] for r in rows if r["bp"] == "perceptron" and r["budget_kb"] == 4})
if len(hs) > 1:
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for wl in dict.fromkeys(r["workload"] for r in rows):
        pts = sorted((r["hist"], r["mispred_rate"]) for r in
                     sel("perceptron", 4, wl) if r["hist"])
        ax.plot(*zip(*pts), marker="o", lw=1.6, label=wl)
    ax.set_xlabel("perceptron history length h", color=INK)
    ax.set_ylabel("misprediction rate (%)", color=INK)
    ax.set_title("History-length sweep, 4 KB perceptron", loc="left",
                 color=INK, fontsize=11)
    style(ax)
    ax.legend(frameon=False, fontsize=8, loc="center left",
              bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "fig4_history_sweep.png"), dpi=160,
                bbox_inches="tight")
    plt.close(fig)
print("figures in", OUT)
