// Linux-only, unmeasured peak probe. Fork from this small fresh process
// to avoid attributing the Python parent and its input buffers to the tool.
#define _GNU_SOURCE
#include <stdio.h>
#include <unistd.h>
#include <errno.h>
#include <sys/resource.h>
#include <sys/wait.h>

int main(int argc, char **argv) {
    if (argc < 3) return 2;
    pid_t pid = fork();
    if (pid < 0) return 3;
    if (!pid) {
        execv(argv[2], &argv[2]);
        _exit(127);
    }
    int status;
    struct rusage usage;
    while (wait4(pid, &status, 0, &usage) < 0)
        if (errno != EINTR) return 4;
    if (!WIFEXITED(status) || WEXITSTATUS(status)) return 5;
    FILE *f = fopen(argv[1], "w");
    if (!f) return 6;
    if (fprintf(f, "%ld\n", usage.ru_maxrss) < 0) return 7;
    return fclose(f) == 0 ? 0 : 8;
}
