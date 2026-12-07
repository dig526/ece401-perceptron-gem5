/* Perceptron table of Jimenez & Lin, HPCA 2001.
 * Holds the weights and implements the dot product and the training rule.
 * It has no gem5 dependencies, so tests/perceptron_unit can build it alone;
 * the gem5 predictor class that uses it is in perceptron.hh.
 */

#ifndef __CPU_PRED_PERCEPTRON_CORE_HH__
#define __CPU_PRED_PERCEPTRON_CORE_HH__

#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace gem5
{

namespace branch_prediction
{

/**
 * A table of perceptrons. Perceptron i owns (historyLength + 1) signed,
 * saturating weights: w[0] is the bias weight (input x0 = 1) and w[1..h]
 * correspond to the h most recent global-history outcomes, where bit k-1 of
 * the history word is the k-th most recent outcome (1 = taken -> x = +1,
 * 0 = not taken -> x = -1).
 */
class PerceptronTable
{
  public:
    /** Result of a training step, for statistics. */
    struct TrainResult
    {
        bool trained = false;       // weights were touched
        bool mispredicted = false;  // reason: sign(y) != outcome
        bool lowConfidence = false; // reason: correct but |y| <= theta
        unsigned saturations = 0;   // weights that hit the clip bound
    };

    /** Default threshold from the paper: floor(1.93 h + 14). */
    static int
    defaultThreshold(unsigned history_length)
    {
        return static_cast<int>(1.93 * history_length + 14.0);
    }

    PerceptronTable(unsigned num_perceptrons, unsigned history_length,
                    unsigned weight_bits, int threshold)
        : numPerceptrons(num_perceptrons), histLen(history_length),
          weightBits(weight_bits),
          theta(threshold < 0 ? defaultThreshold(history_length) : threshold),
          // one bit is the sign, so weights are clipped to +-(2^(bits-1) - 1)
          wMax((1 << (weight_bits - 1)) - 1),
          weights(static_cast<size_t>(num_perceptrons) * (history_length + 1),
                  0)
    {
        assert(num_perceptrons > 0);
        assert(history_length >= 1 && history_length <= 64);
        assert(weight_bits >= 2 && weight_bits <= 15);
    }

    /** y = w0 + sum_i x_i * w_i */
    int
    output(unsigned idx, uint64_t hist) const
    {
        const int16_t *w = row(idx);
        int y = w[0];
        for (unsigned i = 1; i <= histLen; i++) {
            // bit (i-1) of hist is the i-th most recent outcome
            y += ((hist >> (i - 1)) & 1) ? w[i] : -w[i];
        }
        return y;
    }

    /** Prediction rule: taken iff y >= 0. */
    static bool predict(int y) { return y >= 0; }

    /**
     * Training rule: if the prediction was wrong or |y| <= theta, move every
     * weight one step towards agreement with the outcome t (+1/-1):
     *   w0 += t;  w_i += t * x_i   (clipped to +/- wMax)
     * @param y the output computed at prediction time with this same hist.
     */
    TrainResult
    train(unsigned idx, uint64_t hist, bool taken, int y)
    {
        TrainResult r;
        const bool correct = (predict(y) == taken);
        const bool low_conf = std::abs(y) <= theta;
        // Train only on a mispredict or when the output is not far enough
        // from zero (|y| <= theta); a confident correct prediction is left alone.
        if (correct && !low_conf)
            return r;

        r.trained = true;
        r.mispredicted = !correct;
        r.lowConfidence = correct && low_conf;

        int16_t *w = row(idx);
        const int t = taken ? 1 : -1;
        r.saturations += bump(w[0], t);
        for (unsigned i = 1; i <= histLen; i++) {
            const int x = ((hist >> (i - 1)) & 1) ? 1 : -1;
            r.saturations += bump(w[i], t * x);
        }
        return r;
    }

    int weight(unsigned idx, unsigned i) const { return row(idx)[i]; }
    int threshold() const { return theta; }
    int maxWeight() const { return wMax; }
    unsigned numEntries() const { return numPerceptrons; }
    unsigned historyLength() const { return histLen; }

    /** Storage cost in bits (weights only; as counted in the paper). */
    uint64_t
    storageBits() const
    {
        return static_cast<uint64_t>(numPerceptrons) * (histLen + 1) *
               weightBits;
    }

  private:
    /** Add delta to a weight, clip it to +-wMax, return 1 if it was clipped. */
    unsigned
    bump(int16_t &w, int delta)
    {
        int v = w + delta;
        unsigned sat = 0;
        if (v > wMax) {
            v = wMax;
            sat = 1;
        } else if (v < -wMax) {
            v = -wMax;
            sat = 1;
        }
        w = static_cast<int16_t>(v);
        return sat;
    }

    int16_t *row(unsigned idx)
    {
        assert(idx < numPerceptrons);
        return &weights[static_cast<size_t>(idx) * (histLen + 1)];
    }
    const int16_t *row(unsigned idx) const
    {
        assert(idx < numPerceptrons);
        return &weights[static_cast<size_t>(idx) * (histLen + 1)];
    }

    const unsigned numPerceptrons;
    const unsigned histLen;
    const unsigned weightBits;
    const int theta;
    const int wMax;
    std::vector<int16_t> weights;
};

} // namespace branch_prediction
} // namespace gem5

#endif // __CPU_PRED_PERCEPTRON_CORE_HH__
