/* corr: long-distance, linearly separable correlation.
 *
 * Branch A has a random outcome a. `dist` independent random filler branches
 * follow (each in a loop, so each contributes ~2 global-history bits: the
 * filler branch and the loop back-edge). Branch B finally repeats A's
 * outcome. B is perfectly predictable from global history bit
 *   ~ 2*dist + 2 branches back,
 * and the function "B = history bit k" is linearly separable, so a perceptron
 * with history >= that distance learns it using one weight, while a
 * gshare indexed by <= 14 history bits cannot see it at all.
 *
 * usage: corr [iterations=40000] [dist=8]   (dist <= 30)
 */
#include "common.h"

int main(int argc, char **argv)
{
    long n = argc > 1 ? atol(argv[1]) : 40000;
    int dist = argc > 2 ? atoi(argv[2]) : 8;
    if (dist > 30) dist = 30;
    uint64_t acc = 0, taken_b = 0;

    for (long i = 0; i < n; i++) {
        uint32_t r = rng32();
        int a = r & 1;
        OPAQUE(a);
        if (a) { acc += 3; CLOBBER(); } else { acc ^= 5; CLOBBER(); } /* A */

        for (int k = 0; k < dist; k++) {                  /* fillers */
            int f = (r >> (k + 1)) & 1;
            OPAQUE(f);
            if (f) { acc += 7; CLOBBER(); } else { acc ^= 9; CLOBBER(); }
        }

        OPAQUE(a);
        if (a) { taken_b++; acc += 11; CLOBBER(); }       /* B == A */
        else   { acc ^= 13; CLOBBER(); }
    }
    printf("corr n=%ld dist=%d taken_b=%llu checksum=%llu\n", n, dist,
           (unsigned long long)taken_b, (unsigned long long)acc);
    return 0;
}
