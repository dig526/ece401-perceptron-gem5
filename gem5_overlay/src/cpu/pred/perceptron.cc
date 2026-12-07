/* PerceptronBP: gem5 side of the perceptron predictor. Handles the
 * speculative global history (lookup, updateHistories, squash, update) and
 * the statistics; the algorithm is in perceptron_core.hh.
 */

#include "cpu/pred/perceptron.hh"

#include <cassert>
#include <cstdlib>

#include "base/logging.hh"

namespace gem5
{

namespace branch_prediction
{

PerceptronBP::PerceptronBP(const PerceptronBPParams &params)
    : ConditionalPredictor(params),
      table(params.numPerceptrons, params.historyLength, params.weightBits,
            params.threshold),
      historyMask(params.historyLength >= 64 ?
                  ~0ULL : (1ULL << params.historyLength) - 1),
      uncondInHistory(params.uncondInHistory),
      globalHistory(params.numThreads, 0),
      stats(this)
{
    // history is stored in one 64-bit word; weights are int16_t
    fatal_if(params.historyLength < 1 || params.historyLength > 64,
             "PerceptronBP: historyLength must be in [1, 64]\n");
    fatal_if(params.weightBits < 2 || params.weightBits > 15,
             "PerceptronBP: weightBits must be in [2, 15]\n");
    fatal_if(params.numPerceptrons < 1,
             "PerceptronBP: numPerceptrons must be >= 1\n");
    // print the real storage so each run records its configuration
    inform("PerceptronBP: %u perceptrons x (%u+1) weights x %u bits = "
           "%.2f KB, theta = %d\n", params.numPerceptrons,
           params.historyLength, params.weightBits,
           table.storageBits() / 8.0 / 1024.0, table.threshold());
}

PerceptronBP::PerceptronStats::PerceptronStats(statistics::Group *parent)
    : statistics::Group(parent),
      ADD_STAT(lookups, statistics::units::Count::get(),
               "Conditional branch lookups"),
      ADD_STAT(lowConfidenceLookups, statistics::units::Count::get(),
               "Lookups with |y| <= theta (low confidence)"),
      ADD_STAT(trainEvents, statistics::units::Count::get(),
               "Committed branches that triggered a weight update"),
      ADD_STAT(trainOnMispredict, statistics::units::Count::get(),
               "Weight updates caused by a misprediction"),
      ADD_STAT(trainOnLowConfidence, statistics::units::Count::get(),
               "Weight updates on a correct but low-confidence prediction"),
      ADD_STAT(weightSaturations, statistics::units::Count::get(),
               "Weight increments/decrements clipped at the weight bound"),
      ADD_STAT(absOutputSum, statistics::units::Count::get(),
               "Sum of |y| over all lookups"),
      ADD_STAT(avgAbsOutput, statistics::units::Count::get(),
               "Average |y| (prediction confidence)")
{
    avgAbsOutput = absOutputSum / lookups;
}

// Select a perceptron by the PC (after dropping the instruction-alignment
// bits). The paper does not specify the hash, so we use PC modulo table size.
unsigned
PerceptronBP::indexOf(Addr pc) const
{
    return static_cast<unsigned>((pc >> instShiftAmt) % table.numEntries());
}

void
PerceptronBP::shiftHistory(ThreadID tid, bool taken)
{
    globalHistory[tid] = ((globalHistory[tid] << 1) | (taken ? 1 : 0)) &
                         historyMask;
}

Prediction
PerceptronBP::lookup(ThreadID tid, Addr pc, void *&bp_history)
{
    // Save what this prediction used; update() and squash() need it later.
    auto *h = new BPHistory;
    h->globalHistory = globalHistory[tid];
    h->index = indexOf(pc);
    h->output = table.output(h->index, h->globalHistory);
    bp_history = static_cast<void *>(h);

    // |y| <= theta means the perceptron is still in its training band
    stats.lookups++;
    stats.absOutputSum += std::abs(h->output);
    if (std::abs(h->output) <= table.threshold())
        stats.lowConfidenceLookups++;

    return predictWithDefaultLatency(PerceptronTable::predict(h->output));
}

void
PerceptronBP::updateHistories(ThreadID tid, Addr pc, bool uncond, bool taken,
                              Addr target, const StaticInstPtr &inst,
                              void *&bp_history)
{
    if (uncond) {
        // Unconditional branches are not looked up; make a placeholder so
        // squash/update have something to restore from.
        auto *h = new BPHistory;
        h->globalHistory = globalHistory[tid];
        h->uncond = true;
        bp_history = static_cast<void *>(h);
        if (uncondInHistory)
            shiftHistory(tid, true);
        return;
    }
    // Conditional branch: add the predicted direction to the history now so
    // the next lookup sees it. squash() or update() corrects it if wrong.
    assert(bp_history);
    shiftHistory(tid, taken);
}

void
PerceptronBP::squash(ThreadID tid, void *&bp_history)
{
    // This branch was on a wrong path and is discarded: restore the history
    // from before it and free the checkpoint. No training happens.
    auto *h = static_cast<BPHistory *>(bp_history);
    globalHistory[tid] = h->globalHistory;
    delete h;
    bp_history = nullptr;
}

void
PerceptronBP::update(ThreadID tid, Addr pc, bool taken, void *&bp_history,
                     bool squashed, const StaticInstPtr &inst, Addr target)
{
    assert(bp_history);
    auto *h = static_cast<BPHistory *>(bp_history);

    if (squashed) {
        // The branch itself was mispredicted: rebuild the history with the
        // real outcome. The checkpoint is kept because the branch still
        // commits later, and that call does the training.
        globalHistory[tid] = h->globalHistory;
        if (!h->uncond)
            shiftHistory(tid, taken);
        else if (uncondInHistory)
            shiftHistory(tid, true);
        return;
    }

    // Commit: train with the history and output saved at lookup time.
    if (!h->uncond) {
        const auto r = table.train(h->index, h->globalHistory, taken,
                                   h->output);
        if (r.trained) {
            stats.trainEvents++;
            if (r.mispredicted)
                stats.trainOnMispredict++;
            if (r.lowConfidence)
                stats.trainOnLowConfidence++;
            stats.weightSaturations += r.saturations;
        }
    }
    delete h;
    bp_history = nullptr;
}

} // namespace branch_prediction
} // namespace gem5
