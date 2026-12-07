# Paper review: Dynamic Branch Prediction with Perceptrons

**Citation.** D. A. Jiménez and C. Lin, "Dynamic Branch Prediction with
Perceptrons," *Proc. 7th Int. Symp. on High-Performance Computer Architecture
(HPCA-7)*, Monterrey, Mexico, 2001, pp. 197–206. DOI 10.1109/HPCA.2001.903263.
Extended version: "Neural Methods for Dynamic Branch Prediction," *ACM TOCS*
20(4), 2002, pp. 369–397.

Section numbers refer to the HPCA-7 paper unless marked TOCS. Numbers were
checked against the HPCA-7 PDF (people.engr.tamu.edu/djimenez/pdfs/hpca7_dist.pdf)
and the threshold formula against the TOCS version.

## 1. Motivation
Two-level predictors (gshare, bi-mode, ...) index a table of 2-bit counters
with a hash of PC and global history. The table has 2^k entries for k history
bits, so **cost grows exponentially with history length**; designers are forced
to use short histories (4 KB gshare: 8 bits; bi-mode: 11, paper Table 1) even
though longer histories expose more correlation. Prior work mostly attacked
*aliasing* in those tables; this paper instead changes the *prediction
mechanism* so that cost grows **linearly** in history length.

## 2. Principal contribution
Use a perceptron (single-layer neural network) per branch.

* Inputs x_1..x_h are the last h global-history outcomes encoded +1 (taken) /
  −1 (not taken); x_0 = 1 is a bias. Weights w_0..w_h are small signed integers.
* **Output** y = w_0 + Σ x_i·w_i. **Predict** taken iff y ≥ 0.
* **Training** (after the outcome t ∈ {+1,−1} is known): if sign(y) ≠ t **or**
  |y| ≤ θ then w_0 += t and w_i += t·x_i for every i (saturating). Otherwise
  no change. The |y| ≤ θ clause stops training once the weights are "confident
  enough", which keeps the perceptron able to adapt when behaviour changes.
* **Threshold:** the best θ is a linear function of h (§5.1). The coefficients
  are not legible in the HPCA PDF text; the TOCS version (§6.1.1.2) gives
  θ = ⌊1.93·h + 14⌋, which we use. Weight width is one sign bit plus a
  logarithmic term in θ (§4); §5.1 gives 7 bits at h=12 and 9 bits at h=62,
  which matches 1 + ⌈log2 θ⌉ with the formula above. The TOCS version uses
  8-bit weights.
* **Table:** the PC is hashed to select one perceptron from a table kept in
  SRAM; storage = (#perceptrons)·(h+1)·(weight bits).
* **Hardware:** because x_i = ±1 the dot product is only additions and
  subtractions, and only the sign of y is needed to predict. §6 (Delay)
  estimates that a good implementation at a large budget takes no more than two
  clock cycles, and one cycle is feasible for smaller budgets.
* **Limitation (§3.4):** a perceptron only represents *linearly separable*
  functions (e.g. AND, not XOR).

## 3. Original experimental setup and findings
* 12 SPEC CPU2000 integer benchmarks, test inputs, ≤100 M branches each;
  traces from instrumented gcc 2.95.1 output on an AMD K6-III (§5.1).
  **Trace-driven** accuracy simulator; parameters tuned on the first 10 M
  branches of a composite trace.
* Baselines: gshare and bi-mode (§5.2, Table 1). Fig. 3 plots misprediction
  rate against hardware budget; Fig. 4 gives per-benchmark rates at 4 KB.
* **Headline (Fig. 3, §5.3):** at 4 KB the perceptron's mean (harmonic)
  misprediction rate is **6.89%**, **10.1% lower than gshare and 8.2% lower
  than bi-mode** (bi-mode itself is only 2.1% better than gshare). The averages
  are harmonic means. The perceptron beats gshare on every benchmark except
  186.crafty and 197.parser (Fig. 4).
* Best history at 4 KB (§5.2, Table 1): gshare 8, bi-mode 11, **perceptron 28**.
* **Long history (§5.5, Fig. 7):** with an 8 MB budget the perceptron's best
  history is 62 (4.64%) vs gshare's best of 18 (5.20%).
* **Separability (§3.4, §5.6):** the perceptron does well where linearly
  separable branches dominate and loses where inseparable branches dominate.

## 4. What we reproduce
| Paper result | Our analogue |
|---|---|
| Fig. 3/4: perceptron vs gshare & bi-mode at 4 KB | Fig. 1: misprediction rate / MPKI / IPC at 4 KB on our workloads |
| Table 1 / Fig. 7: longer history is the source of the win | history sweep h ∈ {8..62} at 4 KB; `corr` workload needing 10/18/50 history bits |
| §3.4, §5.6: separable vs inseparable branches | `corr` (separable) vs `xor` (inseparable) micro-workloads |
| Fig. 3 budget sweep | 1–16 KB sweep (mean over workloads) |

Selected central finding to reproduce: **at an equal ~4 KB budget a
global-history perceptron with a long history (h≈28) mispredicts less than
gshare/bi-mode, with the advantage coming from history length and vanishing for
linearly inseparable branches.**

## 5. Critical assessment (what the paper does not tell us)
1. **Accuracy only.** The paper reports no IPC, and its latency argument (§6)
   is not simulated. Our O3 model reports IPC, but we do not model predictor
   latency either (see README, Status).
2. **Trace-driven, immediate update.** Real pipelines update speculatively and
   train at commit; wrong-path branches pollute history. gem5 models this.
3. **Benchmarks/ISA.** x86 SPEC2000 traces vs. our RISC-V micro/mini
   workloads, we do not expect the same absolute rates; we expect the same
   *ordering and mechanism* on workloads built to exercise them.
4. **Unspecified details:** the PC hash, the history policy for unconditional
   branches, and exact θ/width choices. We use `(PC>>1) mod N`, count
   unconditional taken branches in history (matching gem5's other predictors;
   switchable via `uncondInHistory`) and θ = ⌊1.93h+14⌋.
5. **Storage accounting.** We count weights only (no adder or control logic)
   and print the actual bytes of every configuration.
6. **Tuning.** Paper tuned on a composite trace; ours are fixed a priori and
   swept openly, and we report cases with no gain.

## 6. Predictions made before running (outcomes in README, Results)
* `corr` d=8 (needs ~18 bits): perceptron ≪ gshare/bi-mode misprediction.
* `corr` d=24 (needs ~50 bits): only h≥50 perceptron helps.
* `xor`: gshare/bi-mode ≪ perceptron (perceptron ≈ 50% on that branch).
* qsort/textscan: data-dependent branches → differences small; a null or
  negative result is the expected outcome.

Outcome: the `corr` predictions held. The `xor` prediction did not hold with
our default history policy, because the compiled jump instructions that are
shifted into the history make `xor` separable; it held when unconditional
branches were excluded from the history (perceptron 36.3% vs gshare 24.7%).
On qsort the perceptron won, which we had not predicted.

## Sources
* Jiménez & Lin, HPCA-7 (2001): https://people.engr.tamu.edu/djimenez/pdfs/hpca7_dist.pdf
* Jiménez & Lin, TOCS 20(4) (2002): https://cs.utexas.edu/~lin/papers/tocs02.pdf
