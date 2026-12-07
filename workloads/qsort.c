/* qsort: quicksort (median-of-3) + insertion sort on pseudo-random data.
 * Data-dependent comparison branches; a "realistic" kernel.
 * usage: qsort [elements=40000]
 */
#include "common.h"

static uint32_t *a;

static void insertion(long lo, long hi)
{
    for (long i = lo + 1; i <= hi; i++) {
        uint32_t v = a[i];
        long j = i - 1;
        while (j >= lo && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static void quick(long lo, long hi)
{
    while (hi - lo > 12) {
        long mid = lo + (hi - lo) / 2;
        if (a[mid] < a[lo]) { uint32_t t = a[mid]; a[mid] = a[lo]; a[lo] = t; }
        if (a[hi] < a[lo])  { uint32_t t = a[hi];  a[hi] = a[lo];  a[lo] = t; }
        if (a[hi] < a[mid]) { uint32_t t = a[hi];  a[hi] = a[mid]; a[mid] = t; }
        uint32_t p = a[mid];
        long i = lo, j = hi;
        while (i <= j) {
            while (a[i] < p) i++;
            while (a[j] > p) j--;
            if (i <= j) { uint32_t t = a[i]; a[i] = a[j]; a[j] = t; i++; j--; }
        }
        if (j - lo < hi - i) { quick(lo, j); lo = i; }
        else                 { quick(i, hi); hi = j; }
    }
    insertion(lo, hi);
}

int main(int argc, char **argv)
{
    long n = argc > 1 ? atol(argv[1]) : 40000;
    a = (uint32_t *)malloc(n * sizeof(uint32_t));
    for (long i = 0; i < n; i++) a[i] = rng32();
    quick(0, n - 1);
    int sorted = 1;
    uint64_t sum = 0;
    for (long i = 0; i < n; i++) {
        if (i && a[i - 1] > a[i]) sorted = 0;
        sum += (uint64_t)a[i] * (uint64_t)(i + 1);
    }
    printf("qsort n=%ld sorted=%d checksum=%llu\n", n, sorted,
           (unsigned long long)sum);
    return sorted ? 0 : 1;
}
