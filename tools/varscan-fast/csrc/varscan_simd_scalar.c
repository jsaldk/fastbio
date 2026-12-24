#include "varscan_simd.h"
#include <string.h>

int vs_scan_pileup_scalar(
    const uint8_t *bases,
    size_t blen,
    const uint8_t *quals,
    size_t qlen,
    uint8_t min_qual_ascii,
    VsPileupCounts *out) {
    memset(out, 0, sizeof(*out));
    size_t bi = 0;
    size_t qi = 0;

    while (bi < blen) {
        uint8_t b = bases[bi];
        if (b == '^') {
            bi += 2;
            continue;
        }
        if (b == '$') {
            bi += 1;
            continue;
        }
        if (b == '+' || b == '-') {
            return 1; /* Indel present: fallback to exact indel parser */
        }

        uint8_t q = (qi < qlen) ? quals[qi] : 0;
        bi += 1;
        qi += 1;

        if (q < min_qual_ascii) {
            continue;
        }
        uint64_t phred = (uint64_t)(q - 33u);

        switch (b) {
            case '.':
                out->ref_fwd++;
                out->ref_qsum += phred;
                out->qual_depth++;
                break;
            case ',':
                out->ref_rev++;
                out->ref_qsum += phred;
                out->qual_depth++;
                break;
            case 'A':
                out->a_fwd++;
                out->a_qsum += phred;
                out->qual_depth++;
                break;
            case 'a':
                out->a_rev++;
                out->a_qsum += phred;
                out->qual_depth++;
                break;
            case 'C':
                out->c_fwd++;
                out->c_qsum += phred;
                out->qual_depth++;
                break;
            case 'c':
                out->c_rev++;
                out->c_qsum += phred;
                out->qual_depth++;
                break;
            case 'G':
                out->g_fwd++;
                out->g_qsum += phred;
                out->qual_depth++;
                break;
            case 'g':
                out->g_rev++;
                out->g_qsum += phred;
                out->qual_depth++;
                break;
            case 'T':
                out->t_fwd++;
                out->t_qsum += phred;
                out->qual_depth++;
                break;
            case 't':
                out->t_rev++;
                out->t_qsum += phred;
                out->qual_depth++;
                break;
            case '*':
                out->star_cnt++;
                out->qual_depth++;
                break;
            case 'N':
            case 'n':
                out->n_cnt++;
                out->qual_depth++;
                break;
            case '<':
            case '>':
                break;
            default:
                break;
        }
    }
    return 0;
}
