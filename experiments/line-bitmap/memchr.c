// Portable control for exactly the same packed output.
#include <stddef.h>
#include <stdint.h>
#include <string.h>

int lf_bitmap(const uint8_t *input, size_t n, uint8_t *output) {
    if (!n) return 0;
    memset(output, 0, n / 8 + (n % 8 != 0));
    size_t i = 0;
    while (i < n) {
        const uint8_t *p = memchr(input + i, '\n', n - i);
        if (!p) break;
        i = (size_t)(p - input);
        output[i / 8] |= (uint8_t)(1U << (i % 8));
        ++i;
    }
    return 0;
}
