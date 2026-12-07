/* textscan: a wc/tokenizer-style state machine over pseudo-text.
 * Branches depend on character classes: short-range structure (word
 * lengths 1..9, spaces, digits, newlines) plus noise.
 * usage: textscan [bytes=300000]
 */
#include "common.h"

int main(int argc, char **argv)
{
    long n = argc > 1 ? atol(argv[1]) : 300000;
    unsigned char *buf = (unsigned char *)malloc(n + 1);
    long p = 0;
    while (p < n) {                       /* generate */
        uint32_t r = rng32();
        int kind = r & 7;
        int len = 1 + ((r >> 3) % 9);
        for (int k = 0; k < len && p < n; k++, p++) {
            uint32_t q = rng32();
            buf[p] = (kind == 0) ? '0' + (q % 10)
                   : (kind == 1) ? ",.;:!?"[q % 6]
                   : 'a' + (q % 26);
        }
        if (p < n) buf[p++] = ((r >> 12) % 11 == 0) ? '\n' : ' ';
    }
    uint64_t words = 0, numbers = 0, punct = 0, lines = 0, longest = 0;
    uint64_t cur = 0;
    int state = 0;                        /* 0 space, 1 alpha, 2 digit */
    for (long i = 0; i < n; i++) {
        unsigned char c = buf[i];
        if (c == ' ' || c == '\n') {
            if (state != 0) { if (cur > longest) longest = cur; }
            state = 0; cur = 0;
            if (c == '\n') lines++;
        } else if (c >= '0' && c <= '9') {
            if (state != 2) { if (state == 0) words++; numbers++; }
            state = 2; cur++;
        } else if (c >= 'a' && c <= 'z') {
            if (state == 0) words++;
            state = 1; cur++;
        } else {
            punct++; cur++;
            if (state == 0) words++;
            state = 1;
        }
    }
    uint64_t chk = words * 1000003ULL + numbers * 10007ULL + punct * 101ULL +
                   lines * 7ULL + longest;
    printf("textscan n=%ld words=%llu numbers=%llu punct=%llu lines=%llu "
           "longest=%llu checksum=%llu\n", n, (unsigned long long)words,
           (unsigned long long)numbers, (unsigned long long)punct,
           (unsigned long long)lines, (unsigned long long)longest,
           (unsigned long long)chk);
    return 0;
}
