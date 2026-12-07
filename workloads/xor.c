/* xor: linearly INSEPARABLE correlation (paper Sec. 3.4 / 5.6).
 * Branch C's outcome is the XOR of the two preceding random branches A, B.
 * A table of 2-bit counters indexed by (PC ^ history) can learn this;
 * a single perceptron cannot represent XOR, so with only conditional branches
 * in the history the perceptron should lose. In our RISC-V binary the jumps
 * between the three branches also enter the history and make the function
 * separable (see README, Results).
 *
 * usage: xor [iterations=150000]
 */
#include "common.h"

int main(int argc, char **argv)
{
    long n = argc > 1 ? atol(argv[1]) : 150000;
    uint64_t acc = 0, taken_c = 0;
    for (long i = 0; i < n; i++) {
        uint32_t r = rng32();
        int a = r & 1, b = (r >> 1) & 1;
        OPAQUE(a); OPAQUE(b);
        if (a) { acc += 3; CLOBBER(); } else { acc ^= 5; CLOBBER(); }
        if (b) { acc += 7; CLOBBER(); } else { acc ^= 9; CLOBBER(); }
        int c = a ^ b;
        OPAQUE(c);
        if (c) { taken_c++; acc += 11; CLOBBER(); }
        else   { acc ^= 13; CLOBBER(); }
    }
    printf("xor n=%ld taken_c=%llu checksum=%llu\n", n,
           (unsigned long long)taken_c, (unsigned long long)acc);
    return 0;
}
