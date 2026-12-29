/* Compile from the tool root
   cc -O3 -std=gnu11 -ffp-contract=off -fno-fast-math tests/check_leaf_mask.c csrc/ft_leaf_mask.c -o /tmp/check-leaf && /tmp/check-leaf */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int ft_seq_mask(const unsigned char *, const unsigned char *, int, const double *, double *);

static uint32_t state = 19173;
static uint32_t draw(void) {
    state = state * 1664525u + 1013904223u;
    return state >> 8;
}

int main(void) {
    double matrix[400];
    for (int i = 0; i < 400; ++i) matrix[i] = (draw() % 113) / 37.0;
    int cases = 0;
    int widths[] = {32, 33, 63, 64, 65, 95, 96, 127, 128, 129, 255, 256, 257, 513, 4097};
    for (size_t w = 0; w < sizeof widths / sizeof *widths; ++w) {
        int n = widths[w];
        unsigned char *pa = malloc(n + 1), *pb = malloc(n + 3);
        if (!pa || !pb) return 1;
        unsigned char *a = pa + 1, *b = pb + 3;
        for (int rate = 0; rate <= 100; ++rate) {
            for (int i = 0; i < n; ++i) {
                a[i] = draw() % 100 < (unsigned)rate ? 127 : draw() % 20;
                b[i] = draw() % 100 < (unsigned)rate ? 127 : draw() % 20;
            }
            for (int mat = 0; mat < 2; ++mat) {
                int count = 0;
                double want = 0.0, got = -1;
                for (int i = 0; i < n; ++i) {
                    if (a[i] == 127 || b[i] == 127) continue;
                    ++count;
                    want += mat ? matrix[20 * a[i] + b[i]] : (a[i] != b[i]);
                }
                int used = ft_seq_mask(a, b, n, mat ? matrix : NULL, &got);
                if (cases == 0 && used == -1) {
                    puts("SKIP AVX2 + POPCNT unavailable");
                    return 77;
                }
                if (used != count || memcmp(&got, &want, sizeof got)) {
                    fprintf(stderr, "mismatch n=%d rate=%d matrix=%d\n", n, rate, mat);
                    return 1;
                }
                ++cases;
            }
        }
        for (int j = 0; j < n; j += n - 1) {
            double top = -9.0;
            a[j] = 255;
            b[j] = 0;
            if (ft_seq_mask(a, b, n, matrix, &top) != -1 || top != -9.0) return 1;
            a[j] = 127;
        }
        free(pa);
        free(pb);
    }
    printf("PASS %d bitwise sum/count pairs and invalid-code fallback\n", cases);
    return 0;
}
