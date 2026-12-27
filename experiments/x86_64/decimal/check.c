#define _GNU_SOURCE
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

extern size_t fb_u64(unsigned char *, uint64_t);
extern size_t fb_tabbed(unsigned char *, const uint64_t *, size_t);
static size_t checks;
static void check(unsigned char *dst, uint64_t x) {
    unsigned char want[22];
    memset(want, 0xa5, sizeof want);
    int n = snprintf((char *)want + 1, 21, "%" PRIu64, x);
    if (n < 1 || n > 20) abort();
    want[n + 1] = 0xa5;
    memset(dst - 1, 0xa5, sizeof want);
    if (fb_u64(dst, x) != (size_t)n || memcmp(want, dst - 1, sizeof want)) {
        fprintf(stderr, "byte or canary mismatch for %" PRIu64 "\n", x);
        exit(EXIT_FAILURE);
    }
    checks++;
}

int main(void) {
    unsigned char scratch[96];
    for (uint64_t x = 0; x < 1000000; x++) check(scratch + 1 + x % 64, x);
    uint64_t state = 17;
    for (size_t i = 0; i < 1000000; i++) {
        state = state * UINT64_C(6364136223846793005) + 1;
        check(scratch + 1 + i % 64, state);
    }
    for (uint64_t base = 2; base <= 10; base += 8) {
        for (uint64_t x = 1; ; x *= base) {
            for (int d = -1; d <= 1; d++) check(scratch + 1, x + d);
            if (x > UINT64_MAX / base) break;
        }
    }
    check(scratch + 1, UINT64_MAX);
    size_t page = (size_t)sysconf(_SC_PAGESIZE);
    unsigned char *p = mmap(NULL, 3 * page, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
    if (p == MAP_FAILED || mprotect(p + page, page, PROT_READ | PROT_WRITE)) return 2;
    uint64_t vals[] = {0, 9, 10, 99, 100, 9999, 10000, 100000000, UINT64_MAX};
    const size_t count = sizeof vals / sizeof vals[0];
    for (size_t i = 0; i < count; i++) {
        size_t a = fb_u64(p + page, vals[i]);
        size_t b = fb_u64(p + page * 2 - 20, vals[i]);
        if (a < 1 || a > 20 || a != b || memcmp(p + page, p + 2 * page - 20, a)) abort();
    }
    const char expected[] = "0\t9\t10\t99\t100\t9999\t10000\t100000000\t18446744073709551615\t";
    if (fb_tabbed(p, vals, 0) != 0) abort();
    unsigned char *out = p + 2 * page - 21 * count;
    if (fb_tabbed(out, vals, count) != sizeof expected - 1 ||
        memcmp(out, expected, sizeof expected - 1)) abort();
    munmap(p, 3 * page);
    printf("%zu scalar comparisons passed with canaries. Guard pages and tabbed batches passed.\n", checks);
}
