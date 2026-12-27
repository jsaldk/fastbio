// CPU-only test double. Checks the System V call boundary and copies a
// sentinel. Nothing in this file implements MMA or ships in the launcher.
#include <stddef.h>
#include <string.h>

static unsigned char storage[1280];
static int mod, ctx, fn;

int cuInit(unsigned flags) { return flags != 0; }
int cuDeviceGet(int *d, int index) { *d = 17; return index != 0; }
int cuDevicePrimaryCtxRetain(void **p, int d) { *p = &ctx; return d != 17; }
int cuCtxSetCurrent(void *p) { return p && p != &ctx; }
int cuModuleLoadData(void **p, const char *src) {
    *p = &mod;
    return !strstr(src, "mma.sync.aligned.m16n8k16");
}
int cuModuleGetFunction(void **p, void *m, const char *s) {
    *p = &fn;
    return m != &mod || strcmp(s, "tile");
}
int cuMemAlloc_v2(void **p, size_t n) { *p = storage; return n != sizeof storage; }
int cuMemcpyHtoD_v2(void *dst, const void *src, size_t n) {
    if (dst != storage || n != 768) return 1;
    memcpy(dst, src, n);
    return 0;
}
int cuLaunchKernel(void *f, unsigned x, unsigned y, unsigned z,
                   unsigned bx, unsigned by, unsigned bz,
                   unsigned shared, void *stream, void **args, void **extra) {
    if (f != &fn || x != 1 || y != 1 || z != 1 || bx != 32 || by != 1 || bz != 1 ||
        shared || stream || extra || !args || *(void **)args[0] != storage) return 1;
    for (unsigned i = 0; i < 768; i++) if (storage[i] != (unsigned char)i) return 1;
    memcpy(storage+768, storage, 512);
    return 0;
}
int cuCtxSynchronize(void) { return 0; }
int cuMemcpyDtoH_v2(void *dst, const void *src, size_t n) {
    if (src != storage+768 || n != 512) return 1;
    memcpy(dst, src, n);
    return 0;
}
int cuMemFree_v2(void *p) { return p != storage; }
int cuModuleUnload(void *m) { return m != &mod; }
int cuDevicePrimaryCtxRelease_v2(int d) { return d != 17; }
