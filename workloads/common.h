/* Shared helpers for the ECE 401 branch-predictor workloads.
 * Everything is fixed-width and deterministic so that the checksum printed
 * by each program is identical on the host (x86-64) and on RV64 under gem5.
 */
#ifndef BP_COMMON_H
#define BP_COMMON_H
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static uint64_t rng_state = 88172645463325252ULL;
static inline uint32_t rng32(void)   /* xorshift64 */
{
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 32);
}

/* Prevent the compiler from folding/if-converting branches on `v`. */
#define OPAQUE(v) __asm__ volatile("" : "+r"(v))
#define CLOBBER() __asm__ volatile("" ::: "memory")
#endif
