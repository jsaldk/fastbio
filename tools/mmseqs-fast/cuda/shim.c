// Host shim for the mmseqs-fast CUDA kernels: dlopens libcuda.so.1 (driver API only, no
// cudart, no link-time CUDA dependency) and loads the embedded fatbin. The Rust side
// (src/gpu/) dlopens this library and drives everything through these few entry points.
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#ifndef FATBIN_PATH
#error "FATBIN_PATH must name the fatbin to embed"
#endif
#ifndef SHIM_FLAVOR
#error "SHIM_FLAVOR must be \"cu13\" or \"cu12\""
#endif

// Standard CUDA fatbin section, so cuobjdump/nvdisasm find the device code.
__asm__(".section .nv_fatbin, \"a\"\n"
        ".balign 64\n"
        ".globl mmsf_fatbin_data\n"
        ".hidden mmsf_fatbin_data\n"
        "mmsf_fatbin_data:\n"
        ".incbin \"" FATBIN_PATH "\"\n"
        ".byte 0\n"
        ".previous\n");
extern const unsigned char mmsf_fatbin_data[];

typedef int CUresult;
typedef int CUdevice;
typedef void *CUcontext;
typedef void *CUmodule;
typedef void *CUfunction;
typedef void *CUstream;
typedef unsigned long long CUdeviceptr;

#define CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT 16
#define CU_DEVICE_ATTRIBUTE_CLOCK_RATE 13
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_DEVICE_ATTRIBUTE_PCI_BUS_ID 33

static struct {
    void *lib;
    CUresult (*Init)(unsigned);
    CUresult (*DriverGetVersion)(int *);
    CUresult (*DeviceGetCount)(int *);
    CUresult (*DeviceGet)(CUdevice *, int);
    CUresult (*DeviceGetName)(char *, int, CUdevice);
    CUresult (*DeviceTotalMem)(size_t *, CUdevice);
    CUresult (*DeviceGetAttribute)(int *, int, CUdevice);
    CUresult (*DevicePrimaryCtxRetain)(CUcontext *, CUdevice);
    CUresult (*CtxSetCurrent)(CUcontext);
    CUresult (*CtxSynchronize)(void);
    CUresult (*ModuleLoadData)(CUmodule *, const void *);
    CUresult (*ModuleGetFunction)(CUfunction *, CUmodule, const char *);
    CUresult (*MemAlloc)(CUdeviceptr *, size_t);
    CUresult (*MemFree)(CUdeviceptr);
    CUresult (*MemcpyHtoD)(CUdeviceptr, const void *, size_t);
    CUresult (*MemcpyDtoH)(void *, CUdeviceptr, size_t);
    CUresult (*MemGetInfo)(size_t *, size_t *);
    CUresult (*LaunchKernel)(CUfunction, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, unsigned, CUstream,
                             void **, void **);
    CUresult (*GetErrorString)(CUresult, const char **);
    CUcontext ctx;
    CUmodule mod;
} g;

static int load_sym(void **dst, const char *name, char *err, int errlen) {
    *dst = dlsym(g.lib, name);
    if (!*dst) {
        snprintf(err, (size_t)errlen, "libcuda.so.1 lacks %s", name);
        return -1;
    }
    return 0;
}

const char *mmsf_cuda_flavor(void) { return SHIM_FLAVOR; }

// Loads the driver and calls cuInit. Returns 0, -1 (driver missing; err set) or a CUresult.
int mmsf_cuda_open(char *err, int errlen) {
    if (g.lib) return 0;
    void *lib = dlopen("libcuda.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        snprintf(err, (size_t)errlen, "cannot load libcuda.so.1: %s", dlerror());
        return -1;
    }
    g.lib = lib;
    struct { void **p; const char *n; } syms[] = {
        {(void **)&g.Init, "cuInit"},
        {(void **)&g.DriverGetVersion, "cuDriverGetVersion"},
        {(void **)&g.DeviceGetCount, "cuDeviceGetCount"},
        {(void **)&g.DeviceGet, "cuDeviceGet"},
        {(void **)&g.DeviceGetName, "cuDeviceGetName"},
        {(void **)&g.DeviceTotalMem, "cuDeviceTotalMem_v2"},
        {(void **)&g.DeviceGetAttribute, "cuDeviceGetAttribute"},
        {(void **)&g.DevicePrimaryCtxRetain, "cuDevicePrimaryCtxRetain"},
        {(void **)&g.CtxSetCurrent, "cuCtxSetCurrent"},
        {(void **)&g.CtxSynchronize, "cuCtxSynchronize"},
        {(void **)&g.ModuleLoadData, "cuModuleLoadData"},
        {(void **)&g.ModuleGetFunction, "cuModuleGetFunction"},
        {(void **)&g.MemAlloc, "cuMemAlloc_v2"},
        {(void **)&g.MemFree, "cuMemFree_v2"},
        {(void **)&g.MemcpyHtoD, "cuMemcpyHtoD_v2"},
        {(void **)&g.MemcpyDtoH, "cuMemcpyDtoH_v2"},
        {(void **)&g.MemGetInfo, "cuMemGetInfo_v2"},
        {(void **)&g.LaunchKernel, "cuLaunchKernel"},
        {(void **)&g.GetErrorString, "cuGetErrorString"},
    };
    for (size_t i = 0; i < sizeof(syms) / sizeof(syms[0]); i++)
        if (load_sym(syms[i].p, syms[i].n, err, errlen)) {
            g.lib = NULL;
            dlclose(lib);
            return -1;
        }
    CUresult r = g.Init(0);
    if (r) {
        g.lib = NULL;
        dlclose(lib);
        snprintf(err, (size_t)errlen, "cuInit failed with CUDA error %d", r);
    }
    return r;
}

const char *mmsf_cuda_error_string(int code) {
    const char *s = NULL;
    if (g.GetErrorString && g.GetErrorString(code, &s) == 0 && s) return s;
    return "unknown CUDA error";
}

int mmsf_cuda_driver_version(int *v) { return g.DriverGetVersion(v); }
int mmsf_cuda_device_count(int *n) { return g.DeviceGetCount(n); }

int mmsf_cuda_device_info(int ordinal, char *name, int namelen, size_t *mem, int *major, int *minor, int *sms,
                          int *clock_khz, int *pci_bus) {
    CUdevice d;
    CUresult r = g.DeviceGet(&d, ordinal);
    if (r) return r;
    if ((r = g.DeviceGetName(name, namelen, d))) return r;
    if ((r = g.DeviceTotalMem(mem, d))) return r;
    if ((r = g.DeviceGetAttribute(major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, d))) return r;
    if ((r = g.DeviceGetAttribute(minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, d))) return r;
    if ((r = g.DeviceGetAttribute(sms, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, d))) return r;
    if ((r = g.DeviceGetAttribute(clock_khz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, d))) return r;
    return g.DeviceGetAttribute(pci_bus, CU_DEVICE_ATTRIBUTE_PCI_BUS_ID, d);
}

// Makes the primary context of `ordinal` current and loads the embedded module.
// Fails with the driver's code when it cannot use this fatbin (too old / no matching image).
int mmsf_cuda_init_device(int ordinal) {
    CUdevice d;
    CUresult r = g.DeviceGet(&d, ordinal);
    if (r) return r;
    if ((r = g.DevicePrimaryCtxRetain(&g.ctx, d))) return r;
    if ((r = g.CtxSetCurrent(g.ctx))) return r;
    return g.ModuleLoadData(&g.mod, mmsf_fatbin_data);
}

// Every call below first binds the context to the calling thread.
#define CUR() do { CUresult rr = g.CtxSetCurrent(g.ctx); if (rr) return rr; } while (0)

int mmsf_cuda_function(const char *name, void **f) { CUR(); return g.ModuleGetFunction((CUfunction *)f, g.mod, name); }
int mmsf_cuda_alloc(uint64_t *p, size_t n) { CUR(); return g.MemAlloc((CUdeviceptr *)p, n ? n : 1); }
int mmsf_cuda_free(uint64_t p) { CUR(); return g.MemFree((CUdeviceptr)p); }
int mmsf_cuda_htod(uint64_t dst, const void *src, size_t n) { CUR(); return n ? g.MemcpyHtoD((CUdeviceptr)dst, src, n) : 0; }
int mmsf_cuda_dtoh(void *dst, uint64_t src, size_t n) { CUR(); return n ? g.MemcpyDtoH(dst, (CUdeviceptr)src, n) : 0; }
int mmsf_cuda_mem_info(size_t *free_b, size_t *total_b) { CUR(); return g.MemGetInfo(free_b, total_b); }
int mmsf_cuda_sync(void) { CUR(); return g.CtxSynchronize(); }
int mmsf_cuda_launch(void *f, unsigned gx, unsigned gy, unsigned gz, unsigned bx, unsigned by, unsigned bz, unsigned smem,
                     void **args) {
    CUR();
    return g.LaunchKernel(f, gx, gy, gz, bx, by, bz, smem, NULL, args, NULL);
}
