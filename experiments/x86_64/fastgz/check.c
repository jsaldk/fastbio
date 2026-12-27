#define _GNU_SOURCE
#include <assert.h>
#include <errno.h>
#include <fcntl.h>
#include <signal.h>
#include <stdio.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>

extern int x64_fill_block(int, void *, size_t, size_t *);
static volatile sig_atomic_t caught;
static void tick(int sig) { (void)sig; caught = 1; }

int main(void) {
    const size_t page = (size_t)sysconf(_SC_PAGESIZE);
    char *m = mmap(NULL, 2 * page, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(m != MAP_FAILED && mprotect(m + page, page, PROT_NONE) == 0);
    char *tail = m + page - 8;
    memset(tail - 1, 'X', 9);
    size_t n = 99;
    assert(x64_fill_block(-1, tail, 0, &n) == 0 && n == 0);
    assert(x64_fill_block(-1, tail, 8, &n) == -EBADF && n == 0);
    int f[2];
    assert(pipe2(f, O_NONBLOCK) == 0);
    assert(write(f[1], "abc", 3) == 3);
    assert(x64_fill_block(f[0], tail, 8, &n) == -EAGAIN && n == 3);
    assert(memcmp(tail - 1, "XabcXXXXX", 9) == 0);
    assert(write(f[1], "123456789", 9) == 9);
    close(f[1]);
    assert(x64_fill_block(f[0], tail, 8, &n) == 0 && n == 8);
    assert(memcmp(tail - 1, "X12345678", 9) == 0);
    assert(x64_fill_block(f[0], tail, 8, &n) == 0 && n == 1 && tail[0] == '9');
    close(f[0]);

    // Periodic signal, no SA_RESTART. Reader must resume after the first 3 bytes.
    assert(pipe(f) == 0);
    assert(write(f[1], "abc", 3) == 3);
    struct sigaction sa = {.sa_handler = tick};
    assert(sigemptyset(&sa.sa_mask) == 0 && sigaction(SIGALRM, &sa, NULL) == 0);
    pid_t pid = fork();
    assert(pid >= 0);
    if (!pid) {
        close(f[0]);
        usleep(75000);
        _exit(write(f[1], "defgh", 5) == 5 ? 0 : 1);
    }
    close(f[1]);
    struct itimerval timer = {{0, 1000}, {0, 1000}};
    assert(setitimer(ITIMER_REAL, &timer, NULL) == 0);
    assert(x64_fill_block(f[0], tail, 8, &n) == 0 && n == 8);
    timer = (struct itimerval){{0, 0}, {0, 0}};
    assert(setitimer(ITIMER_REAL, &timer, NULL) == 0);
    assert(caught && memcmp(tail, "abcdefgh", 8) == 0);
    close(f[0]);
    int status;
    assert(waitpid(pid, &status, 0) == pid && status == 0);
    assert(munmap(m, 2 * page) == 0);
    puts("fill passed zero, EBADF, EAGAIN after prefix, guard, EOF and interrupted reads");
}
