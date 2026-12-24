#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE

#include "ufasta_simd.h"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>
#include <errno.h>

int ufasta_mmap_file(const char *path, const uint8_t **out_ptr, size_t *out_len) {
    *out_ptr = NULL;
    *out_len = 0;
    int fd = open(path, O_RDONLY);
    if (fd < 0) return -1;
    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return -1;
    }
    size_t len = (size_t)st.st_size;
    if (len == 0) {
        close(fd);
        *out_ptr = NULL;
        *out_len = 0;
        return 0;
    }
    void *p = mmap(NULL, len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (p == MAP_FAILED) return -1;
#ifdef MADV_SEQUENTIAL
    (void)madvise(p, len, MADV_SEQUENTIAL);
#endif
    *out_ptr = (const uint8_t *)p;
    *out_len = len;
    return 0;
}

void ufasta_munmap_file(const uint8_t *ptr, size_t len) {
    if (ptr != NULL && len > 0) {
        munmap((void *)ptr, len);
    }
}

/* Write a batch of (ptr, len) slices to fd using writev (handles partial writes). */
int ufasta_writev_all(int fd, const uint8_t *const *ptrs, const size_t *lens, size_t count) {
    struct iovec stack_iov[1024];
    size_t idx = 0;
    while (idx < count) {
        size_t n = count - idx;
        if (n > 1024) n = 1024;
        for (size_t i = 0; i < n; ++i) {
            stack_iov[i].iov_base = (void *)ptrs[idx + i];
            stack_iov[i].iov_len = lens[idx + i];
        }
        size_t cur = 0;
        while (cur < n) {
            ssize_t w = writev(fd, &stack_iov[cur], (int)(n - cur));
            if (w < 0) {
                if (errno == EINTR) continue;
                return -1;
            }
            size_t rem = (size_t)w;
            while (cur < n && rem >= stack_iov[cur].iov_len) {
                rem -= stack_iov[cur].iov_len;
                cur++;
            }
            if (cur < n && rem > 0) {
                stack_iov[cur].iov_base = (uint8_t *)stack_iov[cur].iov_base + rem;
                stack_iov[cur].iov_len -= rem;
            }
        }
        idx += n;
    }
    return 0;
}
