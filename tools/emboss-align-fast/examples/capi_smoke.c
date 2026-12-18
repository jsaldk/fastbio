/* cc -O2 -Iinclude examples/capi_smoke.c -L<dir> -lemboss_align_fast -Wl,-rpath,<dir> */
#include <stdio.h>

#include "emboss_align_fast.h"

int main(void) {
    const char *a = "VLSPADKTNVKAAWGKVGAHAGEYGAEALERMFLSFPTTKTYFPHFDLSHGSAQVKGHGKKVADALTNAVAHVDDMPNALSALSDLHAHKLRVDPVNFKLLSHCLLVTLAAHLPAEFTPAVHASLDKFLASVSTVLTSKYR";
    const char *b = "VHLTPEEKSAVTALWGKVNVDEVGGEALGRLLVVYPWTQRFFESFGDLSTPDAVMGNPKVKAHGKKVLGAFSDGLAHLDNLKGTFATLSELHCDKLHVDPENFRLLGNVLVCVLAHHFGKEFTPPVQAAYQKVVAGVANALAHKYH";
    printf("%s\n", eaf_version());
    for (int prog = 0; prog < 2; prog++) {
        eaf_result r;
        if (eaf_align(prog, a, b, NULL, 9.0f, 2.0f, 0, 10.0f, 0.5f, &r) != 0) {
            fprintf(stderr, "error: %s\n", eaf_last_error());
            return 1;
        }
        printf("%s score %.1f length %d identity %d similarity %d gaps %d start %d,%d\n%s\n%s\n",
               prog ? "water" : "needle", r.score, r.length, r.identity, r.similarity, r.gaps, r.start1, r.start2,
               r.aln_a, r.aln_b);
        eaf_result_free(&r);
    }
    eaf_result bad;
    if (eaf_align(0, a, b, "NOSUCHMATRIX", 9.0f, 2.0f, 0, 10.0f, 0.5f, &bad) == 0) return 1;
    printf("expected error: %s\n", eaf_last_error());
    return 0;
}
