// Stand-alone functional tests of the perceptron algorithm (no gem5 needed).
//   g++ -std=c++17 -O2 -I../../gem5_overlay/src/cpu/pred test_perceptron_core.cpp
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "perceptron_core.hh"

using gem5::branch_prediction::PerceptronTable;

static int failures = 0;
#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            failures++;                                                      \
            std::printf("  FAIL %s:%d: %s  ", __FILE__, __LINE__, #cond);    \
            std::printf(__VA_ARGS__);                                        \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

// Deterministic LCG so results are reproducible everywhere.
static uint64_t lcg_state = 12345;
static uint32_t rnd() {
    lcg_state = lcg_state * 6364136223846793005ULL + 1442695040888963407ULL;
    return static_cast<uint32_t>(lcg_state >> 33);
}

// Drive one perceptron with random global history and a boolean function of
// that history; return steady-state accuracy over the last `measure` steps.
template <typename F>
static double run(PerceptronTable &t, unsigned h, F fn, int warm, int measure)
{
    uint64_t mask = h >= 64 ? ~0ULL : ((1ULL << h) - 1);
    int correct = 0;
    for (int i = 0; i < warm + measure; i++) {
        uint64_t hist = (static_cast<uint64_t>(rnd()) << 32 | rnd()) & mask;
        bool outcome = fn(hist);
        int y = t.output(0, hist);
        if (i >= warm && PerceptronTable::predict(y) == outcome)
            correct++;
        t.train(0, hist, outcome, y);
    }
    return static_cast<double>(correct) / measure;
}

static void test_threshold_formula()
{
    std::puts("threshold = floor(1.93h+14)");
    CHECK(PerceptronTable::defaultThreshold(12) == 37, "h=12");
    CHECK(PerceptronTable::defaultThreshold(28) == 68, "h=28");
    CHECK(PerceptronTable::defaultThreshold(62) == 133, "h=62");
}

static void test_storage()
{
    std::puts("storage accounting");
    PerceptronTable t(128, 28, 8, -1);
    CHECK(t.storageBits() == 128ull * 29 * 8, "bits=%llu",
          (unsigned long long)t.storageBits());
    CHECK(t.storageBits() / 8 == 3712, "bytes");
}

static void test_biased_branches()
{
    std::puts("always-taken / never-taken are learned (bias weight)");
    PerceptronTable a(1, 8, 8, -1), n(1, 8, 8, -1);
    double acc_t = run(a, 8, [](uint64_t) { return true; }, 200, 1000);
    double acc_n = run(n, 8, [](uint64_t) { return false; }, 200, 1000);
    CHECK(acc_t == 1.0, "acc_t=%f", acc_t);
    CHECK(acc_n == 1.0, "acc_n=%f", acc_n);
}

static void test_training_rule_exact()
{
    std::puts("training rule: update iff wrong or |y|<=theta; steps are +-1");
    PerceptronTable t(1, 4, 8, /*theta=*/5);
    // Fresh table: y = 0 -> predict taken, |y| <= theta -> must train.
    uint64_t hist = 0b1010;  // x1..x4 = -1,+1,-1,+1  (bit0 = most recent)
    int y = t.output(0, hist);
    CHECK(y == 0, "y=%d", y);
    auto r = t.train(0, hist, /*taken=*/true, y);
    CHECK(r.trained && r.lowConfidence && !r.mispredicted, "low-conf train");
    CHECK(t.weight(0, 0) == 1, "bias +1");
    CHECK(t.weight(0, 1) == -1 && t.weight(0, 2) == +1 &&
          t.weight(0, 3) == -1 && t.weight(0, 4) == +1, "w_i += t*x_i");
    // Now y = 1 + 1 + 1 + 1 + 1 = 5 -> |y| <= theta (5) -> still trains.
    y = t.output(0, hist);
    CHECK(y == 5, "y=%d", y);
    r = t.train(0, hist, true, y);
    CHECK(r.trained, "|y|==theta trains");
    // y = 2+2+2+2+2 = 10 > theta, correct -> NO update.
    y = t.output(0, hist);
    CHECK(y == 10, "y=%d", y);
    r = t.train(0, hist, true, y);
    CHECK(!r.trained && t.weight(0, 0) == 2, "confident+correct: no update");
    // Wrong and confident -> trains, moves toward not-taken.
    r = t.train(0, hist, false, y);
    CHECK(r.trained && r.mispredicted && t.weight(0, 0) == 1, "mispredict");
}

static void test_saturation()
{
    std::puts("weights clip at +-(2^(b-1)-1)");
    PerceptronTable t(1, 4, 4, /*theta=*/1000);  // 4-bit -> +-7, always train
    for (int i = 0; i < 100; i++) {
        int y = t.output(0, 0xF);
        t.train(0, 0xF, true, y);
    }
    CHECK(t.maxWeight() == 7, "wMax");
    for (unsigned i = 0; i <= 4; i++)
        CHECK(t.weight(0, i) == 7, "w[%u]=%d", i, t.weight(0, i));
    unsigned sat = 0;
    for (int i = 0; i < 10; i++) {
        int y = t.output(0, 0xF);
        sat += t.train(0, 0xF, true, y).saturations;
    }
    CHECK(sat == 50, "saturation count=%u", sat);
    for (int i = 0; i < 100; i++) {
        int y = t.output(0, 0xF);
        t.train(0, 0xF, false, y);
    }
    CHECK(t.weight(0, 0) == -7, "negative clip");
}

static void test_linearly_separable()
{
    std::puts("linearly separable functions are learned (paper Sec. 3.4)");
    {
        PerceptronTable t(1, 8, 8, -1);
        double a = run(t, 8, [](uint64_t h) { return (h & 1) && (h & 2); },
                       20000, 5000);                       // AND of 2 bits
        CHECK(a > 0.99, "AND acc=%f", a);
    }
    {
        PerceptronTable t(1, 12, 8, -1);
        double a = run(t, 12, [](uint64_t h) { return (h >> 11) & 1; },
                       20000, 5000);                       // copy of bit 12
        CHECK(a > 0.99, "copy-bit-12 acc=%f", a);
    }
    {
        PerceptronTable t(1, 16, 8, -1);
        double a = run(t, 16, [](uint64_t h) {
            int s = 0; for (int i = 0; i < 16; i++) s += ((h >> i) & 1);
            return s >= 9; }, 80000, 5000);               // majority vote
        CHECK(a > 0.95, "majority acc=%f", a);
    }
}

static void test_inseparable_xor()
{
    std::puts("XOR (not linearly separable) cannot be learned");
    PerceptronTable t(1, 8, 8, -1);
    double a = run(t, 8, [](uint64_t h) { return ((h & 1) ^ ((h >> 1) & 1)); },
                   20000, 5000);
    CHECK(a < 0.70, "XOR acc=%f (expected ~0.5)", a);
    std::printf("  XOR accuracy = %.3f\n", a);
}

// Minimal gshare model (2-bit counters) for the "long history" contrast.
struct MiniGshare {
    std::vector<uint8_t> c; unsigned bits;
    explicit MiniGshare(unsigned b) : c(1u << b, 1), bits(b) {}
    bool pred(uint64_t pc, uint64_t h) const {
        return c[(pc ^ h) & ((1u << bits) - 1)] >= 2; }
    void upd(uint64_t pc, uint64_t h, bool t) {
        uint8_t &x = c[(pc ^ h) & ((1u << bits) - 1)];
        if (t && x < 3) x++; else if (!t && x > 0) x--; }
};

static void test_long_history_advantage()
{
    std::puts("long-history correlation: perceptron (linear cost) vs gshare");
    const unsigned H = 28;
    const uint64_t mask = (1ULL << H) - 1;
    // outcome = the branch 28 outcomes ago, history otherwise random.
    PerceptronTable p(1, H, 8, -1);
    MiniGshare g(12);  // 4096 entries: its history cannot reach bit 28
    int pc_ok = 0, g_ok = 0, N = 40000, warm = 30000;
    for (int i = 0; i < N; i++) {
        uint64_t hist = (static_cast<uint64_t>(rnd()) << 32 | rnd()) & mask;
        bool out = (hist >> (H - 1)) & 1;
        int y = p.output(0, hist);
        bool pp = PerceptronTable::predict(y);
        bool gp = g.pred(0x40, hist & 0xFFF);
        if (i >= warm) { pc_ok += (pp == out); g_ok += (gp == out); }
        p.train(0, hist, out, y);
        g.upd(0x40, hist & 0xFFF, out);
    }
    double pa = double(pc_ok) / (N - warm), ga = double(g_ok) / (N - warm);
    std::printf("  perceptron(h=28, 232 B) acc=%.3f ; gshare(12-bit hist, 1 KB) "
                "acc=%.3f\n", pa, ga);
    CHECK(pa > 0.99, "perceptron acc=%f", pa);
    CHECK(ga < 0.60, "gshare acc=%f", ga);
}

static void test_independent_rows()
{
    std::puts("different perceptrons do not interfere");
    PerceptronTable t(2, 4, 8, -1);
    for (int i = 0; i < 50; i++) {
        t.train(0, 0, true, t.output(0, 0));
        t.train(1, 0, false, t.output(1, 0));
    }
    CHECK(PerceptronTable::predict(t.output(0, 0)) == true, "row0");
    CHECK(PerceptronTable::predict(t.output(1, 0)) == false, "row1");
}

int main()
{
    test_threshold_formula();
    test_storage();
    test_biased_branches();
    test_training_rule_exact();
    test_saturation();
    test_linearly_separable();
    test_inseparable_xor();
    test_long_history_advantage();
    test_independent_rows();
    if (failures) {
        std::printf("\n%d CHECK(S) FAILED\n", failures);
        return 1;
    }
    std::puts("\nALL PERCEPTRON CORE TESTS PASSED");
    return 0;
}
