/* GshareCondBP: a table of saturating counters indexed by PC xor global
 * history. Counters are trained when a branch commits.
 */

#include "cpu/pred/gshare_cond.hh"

#include <cassert>

#include "base/intmath.hh"
#include "base/logging.hh"

namespace gem5
{

namespace branch_prediction
{

GshareCondBP::GshareCondBP(const GshareCondBPParams &params)
    : ConditionalPredictor(params),
      numEntries(params.numEntries),
      historyBits(params.historyBits ? params.historyBits :
                  ceilLog2(params.numEntries)),
      historyMask(historyBits >= 64 ? ~0ULL : (1ULL << historyBits) - 1),
      uncondInHistory(params.uncondInHistory),
      // a counter above this value predicts taken (upper half of its range)
      takenThreshold((1U << (params.counterBits - 1)) - 1),
      counters(params.numEntries, SatCounter8(params.counterBits)),
      globalHistory(params.numThreads, 0)
{
    fatal_if(!isPowerOf2(numEntries),
             "GshareCondBP: numEntries must be a power of two\n");
    fatal_if(historyBits > 64, "GshareCondBP: historyBits must be <= 64\n");
    inform("GshareCondBP: %u x %u-bit counters = %.2f KB, history = %u "
           "bits\n", numEntries, params.counterBits,
           numEntries * params.counterBits / 8.0 / 1024.0, historyBits);
}

// The table size is a power of two, so the mask keeps the low index bits.
unsigned
GshareCondBP::indexOf(Addr pc, uint64_t hist) const
{
    return static_cast<unsigned>(((pc >> instShiftAmt) ^ hist) &
                                 (numEntries - 1));
}

void
GshareCondBP::shiftHistory(ThreadID tid, bool taken)
{
    globalHistory[tid] = ((globalHistory[tid] << 1) | (taken ? 1 : 0)) &
                         historyMask;
}

Prediction
GshareCondBP::lookup(ThreadID tid, Addr pc, void *&bp_history)
{
    // Save the history used for this prediction so commit-time training
    // updates the same counter.
    auto *h = new BPHistory;
    h->globalHistory = globalHistory[tid];
    bp_history = static_cast<void *>(h);
    return predictWithDefaultLatency(
        counters[indexOf(pc, h->globalHistory)] > takenThreshold);
}

void
GshareCondBP::updateHistories(ThreadID tid, Addr pc, bool uncond, bool taken,
                              Addr target, const StaticInstPtr &inst,
                              void *&bp_history)
{
    if (uncond) {
        auto *h = new BPHistory;
        h->globalHistory = globalHistory[tid];
        h->uncond = true;
        bp_history = static_cast<void *>(h);
        if (uncondInHistory)
            shiftHistory(tid, true);
        return;
    }
    // Conditional branch: add the predicted direction to the history now.
    assert(bp_history);
    shiftHistory(tid, taken);
}

void
GshareCondBP::squash(ThreadID tid, void *&bp_history)
{
    // Wrong-path branch: restore the history from before it, free the checkpoint.
    auto *h = static_cast<BPHistory *>(bp_history);
    globalHistory[tid] = h->globalHistory;
    delete h;
    bp_history = nullptr;
}

void
GshareCondBP::update(ThreadID tid, Addr pc, bool taken, void *&bp_history,
                     bool squashed, const StaticInstPtr &inst, Addr target)
{
    assert(bp_history);
    auto *h = static_cast<BPHistory *>(bp_history);

    if (squashed) {
        // This branch was mispredicted: rebuild the history with the real
        // outcome and keep the checkpoint for the commit-time update.
        globalHistory[tid] = h->globalHistory;
        if (!h->uncond)
            shiftHistory(tid, taken);
        else if (uncondInHistory)
            shiftHistory(tid, true);
        return;
    }

    // Commit: move the counter that made the prediction towards the outcome.
    if (!h->uncond) {
        auto &ctr = counters[indexOf(pc, h->globalHistory)];
        if (taken)
            ++ctr;
        else
            --ctr;
    }
    delete h;
    bp_history = nullptr;
}

} // namespace branch_prediction
} // namespace gem5
