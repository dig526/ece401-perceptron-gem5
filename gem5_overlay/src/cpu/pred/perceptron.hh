/* PerceptronBP: the gem5 predictor class for the perceptron predictor.
 * It keeps one global history register per thread, saves a checkpoint for
 * every branch so the history can be restored after a squash, and trains the
 * weights of PerceptronTable (perceptron_core.hh) when a branch commits.
 */

#ifndef __CPU_PRED_PERCEPTRON_HH__
#define __CPU_PRED_PERCEPTRON_HH__

#include <vector>

#include "base/statistics.hh"
#include "cpu/pred/conditional.hh"
#include "cpu/pred/perceptron_core.hh"
#include "params/PerceptronBP.hh"

namespace gem5
{

namespace branch_prediction
{

/**
 * Global-history perceptron predictor. A hash of the PC selects one
 * perceptron; its dot product with the +1/-1 global history decides the
 * direction; weights are trained on a mispredict or when |y| <= theta.
 */
class PerceptronBP : public ConditionalPredictor
{
  public:
    PerceptronBP(const PerceptronBPParams &params);

    Prediction lookup(ThreadID tid, Addr pc, void *&bp_history) override;
    void updateHistories(ThreadID tid, Addr pc, bool uncond, bool taken,
                         Addr target, const StaticInstPtr &inst,
                         void *&bp_history) override;
    void squash(ThreadID tid, void *&bp_history) override;
    void update(ThreadID tid, Addr pc, bool taken, void *&bp_history,
                bool squashed, const StaticInstPtr &inst,
                Addr target) override;

  private:
    /**
     * Per-branch checkpoint returned through bp_history. The history, output
     * and index seen at lookup are kept so that training at commit uses the
     * same inputs as the prediction did.
     */
    struct BPHistory
    {
        uint64_t globalHistory = 0; // history seen by this branch
        int output = 0;             // y computed at lookup
        unsigned index = 0;         // selected perceptron
        bool uncond = false;        // placeholder for an unconditional branch
    };

    unsigned indexOf(Addr pc) const;
    void shiftHistory(ThreadID tid, bool taken);

    PerceptronTable table;
    const uint64_t historyMask;
    const bool uncondInHistory;
    std::vector<uint64_t> globalHistory;

    struct PerceptronStats : public statistics::Group
    {
        PerceptronStats(statistics::Group *parent);

        statistics::Scalar lookups;
        statistics::Scalar lowConfidenceLookups;
        statistics::Scalar trainEvents;
        statistics::Scalar trainOnMispredict;
        statistics::Scalar trainOnLowConfidence;
        statistics::Scalar weightSaturations;
        statistics::Scalar absOutputSum;
        statistics::Formula avgAbsOutput;
    } stats;
};

} // namespace branch_prediction
} // namespace gem5

#endif // __CPU_PRED_PERCEPTRON_HH__
