// Linux. Measure from before fork through wait4, excluding this launcher's
// startup. Fork from a tiny process so child RSS excludes Python's buffers.
#define _GNU_SOURCE
#include <errno.h>
#include <stdio.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

static long long now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t)) _exit(10);
    return 1000000000LL * t.tv_sec + t.tv_nsec;
}

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    long long start = now();
    pid_t pid = fork();
    if (pid < 0) return 3;
    if (!pid) {
        execv(argv[2], &argv[2]);
        _exit(127);
    }
    int status;
    struct rusage ru;
    while (wait4(pid, &status, 0, &ru) < 0)
        if (errno != EINTR) return 4;
    long long elapsed = now() - start;
    if (!WIFEXITED(status) || WEXITSTATUS(status)) return 5;
    FILE *f = fopen(argv[1], "wx");
    if (!f) return 6;
    if (fprintf(f, "%lld %ld\n", elapsed, ru.ru_maxrss) < 0) return 7;
    return fclose(f) ? 8 : 0;
}
