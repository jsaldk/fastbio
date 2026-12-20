/* Compare the double-double atan2/sin/cos against the reference build's libm.
 * usage: libm_probe REF_BINARY [count] */
#include "oracle.h"
#include "../../csrc/tmf_crmath.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

static uint64_t rs = 88172645463325252ull;
static uint64_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static double urand(void) { return (rnd() >> 11) * (1.0 / 9007199254740992.0); }

int main(int argc, char **argv)
{
    tm_oracle O;
    if (argc < 2 || tm_oracle_load(argv[1], &O)) return 1;
    long n = argc > 2 ? atol(argv[2]) : 1000000, bad_a = 0, bad_s = 0, bad_c = 0, bad_la = 0, bad_ls = 0;
    for (long i = 0; i < n; i++) {
        double y = ldexp(urand(), (int)(rnd() % 40) - 20);
        double x = ldexp(urand() - 0.5, (int)(rnd() % 40) - 20);
        double r = O.atan2(y, x), m = tmf_cr_atan2(y, x), l = atan2(y, x);
        if (memcmp(&r, &m, 8)) { if (bad_a++ < 5) printf("atan2(%a,%a) ref %a dd %a\n", y, x, r, m); }
        if (memcmp(&r, &l, 8)) bad_la++;
        double z = urand() * 3.14159265358979 * (i & 1 ? 1.0 / 3.0 : 1.0), s, c, s2, c2;
        O.sincos(z, &s, &c);
        s2 = tmf_cr_sin(z); c2 = tmf_cr_cos(z);
        if (memcmp(&s, &s2, 8)) { if (bad_s++ < 5) printf("sin(%a) ref %a dd %a\n", z, s, s2); }
        if (memcmp(&c, &c2, 8)) { if (bad_c++ < 5) printf("cos(%a) ref %a dd %a\n", z, c, c2); }
        double ls = sin(z), lc = cos(z);
        if (memcmp(&s, &ls, 8) || memcmp(&c, &lc, 8)) bad_ls++;
    }
    printf("n=%ld  dd mismatches: atan2 %ld sin %ld cos %ld | system libm mismatches: atan2 %ld sincos %ld\n",
           n, bad_a, bad_s, bad_c, bad_la, bad_ls);
    return (bad_a || bad_s || bad_c) ? 1 : 0;
}
