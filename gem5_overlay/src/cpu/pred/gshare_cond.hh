/* GshareCondBP: gshare (McFarling) written for the ConditionalPredictor
 * interface. It is the baseline we compare the perceptron against. History
 * handling (lookup, updateHistories, squash, update) is the same as in
 * PerceptronBP; only the table and the index differ.
 */

#ifndef __CPU_PRED_GSHARE_COND_HH__
#define __CPU_PRED_GSHARE_COND_HH__

#include <vector>

#include "base/sat_counter.hh"
#include "cpu/pred/conditional.hh"
#include "params/GshareCondBP.hh"

namespace gem5
{

namespace branch_prediction
{

/**
 * gshare: index = (PC ^ global history) into a table of n-bit saturating
 * counters. The GshareBP in the gem5 tree uses the older BPredUnit
 * interface, so it cannot be set as conditionalBranchPred.
 */
class GshareCondBP : public ConditionalPredictor
{
  public:
    GshareCondBP(const GshareCondBPParams &params);

    Prediction lookup(ThreadID tid, Addr pc, void *&bp_history) override;
    void updateHistories(ThreadID tid, Addr pc, bool uncond, bool taken,
                         Addr target, const StaticInstPtr &inst,
                         void *&bp_history) override;
    void squash(ThreadID tid, void *&bp_history) override;
    void update(ThreadID tid, Addr pc, bool taken, void *&bp_history,
                bool squashed, const StaticInstPtr &inst,
                Addr target) override;

  private:
    struct BPHistory
    {
        uint64_t globalHistory = 0;
        bool uncond = false;
    };

    unsigned indexOf(Addr pc, uint64_t hist) const;
    void shiftHistory(ThreadID tid, bool taken);

    const unsigned numEntries;
    const unsigned historyBits;
    const uint64_t historyMask;
    const bool uncondInHistory;
    const unsigned takenThreshold;
    std::vector<SatCounter8> counters;
    std::vector<uint64_t> globalHistory;
};

} // namespace branch_prediction
} // namespace gem5

#endif // __CPU_PRED_GSHARE_COND_HH__
