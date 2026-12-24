/*
 *  MEGAHIT-fast Pure CUDA Driver API Host Shim
 *  Links ZERO NVIDIA libraries (runtime dlopen("libcuda.so.1") only).
 *  Copyright (C) 2026 fastbio contributors (derived from MEGAHIT v1.2.9)
 *
 *  This program is free software: you can redistribute it and/or modify
 *  it under the terms of the GNU General Public License as published by
 *  the Free Software Foundation, either version 3 of the License, or
 *  (at your option) any later version.
 *
 *  This program is distributed in the hope that it will be useful,
 *  but WITHOUT ANY WARRANTY; without even the implied warranty of
 *  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 *  GNU General Public License for more details.
 *
 *  You should have received a copy of the GNU General Public License
 *  along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "megahit_cuda.h"
#include "megahit_cuda_fatbin.h"

#include <dlfcn.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Minimal CUDA Driver API ABI definitions (no proprietary headers needed). */
typedef int CUresult;
typedef int CUdevice;
typedef uint64_t CUdeviceptr;
typedef struct CUctx_st *CUcontext;
typedef struct CUmod_st *CUmodule;
typedef struct CUfunc_st *CUfunction;
typedef struct CUstream_st *CUstream;
typedef struct CUevent_st *CUevent;

#define CUDA_SUCCESS 0
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR 75
#define CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR 76
#define CU_EVENT_DEFAULT 0

typedef CUresult (*pfn_cuInit)(unsigned int);
typedef CUresult (*pfn_cuDeviceGetCount)(int *);
typedef CUresult (*pfn_cuDeviceGet)(CUdevice *, int);
typedef CUresult (*pfn_cuDeviceGetName)(char *, int, CUdevice);
typedef CUresult (*pfn_cuDeviceGetAttribute)(int *, int, CUdevice);
typedef CUresult (*pfn_cuDevicePrimaryCtxRetain)(CUcontext *, CUdevice);
typedef CUresult (*pfn_cuDevicePrimaryCtxRelease)(CUdevice);
typedef CUresult (*pfn_cuCtxSetCurrent)(CUcontext);
typedef CUresult (*pfn_cuModuleLoadData)(CUmodule *, const void *);
typedef CUresult (*pfn_cuModuleUnload)(CUmodule);
typedef CUresult (*pfn_cuModuleGetFunction)(CUfunction *, CUmodule,
                                            const char *);
typedef CUresult (*pfn_cuMemAlloc)(CUdeviceptr *, size_t);
typedef CUresult (*pfn_cuMemFree)(CUdeviceptr);
typedef CUresult (*pfn_cuMemcpyHtoD)(CUdeviceptr, const void *, size_t);
typedef CUresult (*pfn_cuMemcpyDtoH)(void *, CUdeviceptr, size_t);
typedef CUresult (*pfn_cuLaunchKernel)(CUfunction, unsigned int, unsigned int,
                                       unsigned int, unsigned int, unsigned int,
                                       unsigned int, unsigned int, CUstream,
                                       void **, void **);
typedef CUresult (*pfn_cuCtxSynchronize)(void);
typedef CUresult (*pfn_cuEventCreate)(CUevent *, unsigned int);
typedef CUresult (*pfn_cuEventRecord)(CUevent, CUstream);
typedef CUresult (*pfn_cuEventSynchronize)(CUevent);
typedef CUresult (*pfn_cuEventElapsedTime)(float *, CUevent, CUevent);
typedef CUresult (*pfn_cuEventDestroy)(CUevent);
typedef CUresult (*pfn_cuGetErrorString)(CUresult, const char **);

typedef struct {
  CUdeviceptr ptr;
  size_t cap;
} GpuBuf;

typedef struct {
  int initialized;
  void *dl_cuda;
  CUdevice dev;
  CUcontext ctx;
  CUmodule mod;

  CUfunction fn_map_reads;
  CUfunction fn_radix_hist;
  CUfunction fn_radix_scan_blocks;
  CUfunction fn_radix_scan_digits;
  CUfunction fn_radix_scatter;
  CUfunction fn_iterate_filter;

  /* Driver API function pointers */
  pfn_cuInit cuInit;
  pfn_cuDeviceGetCount cuDeviceGetCount;
  pfn_cuDeviceGet cuDeviceGet;
  pfn_cuDeviceGetName cuDeviceGetName;
  pfn_cuDeviceGetAttribute cuDeviceGetAttribute;
  pfn_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain;
  pfn_cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease;
  pfn_cuCtxSetCurrent cuCtxSetCurrent;
  pfn_cuModuleLoadData cuModuleLoadData;
  pfn_cuModuleUnload cuModuleUnload;
  pfn_cuModuleGetFunction cuModuleGetFunction;
  pfn_cuMemAlloc cuMemAlloc;
  pfn_cuMemFree cuMemFree;
  pfn_cuMemcpyHtoD cuMemcpyHtoD;
  pfn_cuMemcpyDtoH cuMemcpyDtoH;
  pfn_cuLaunchKernel cuLaunchKernel;
  pfn_cuCtxSynchronize cuCtxSynchronize;
  pfn_cuEventCreate cuEventCreate;
  pfn_cuEventRecord cuEventRecord;
  pfn_cuEventSynchronize cuEventSynchronize;
  pfn_cuEventElapsedTime cuEventElapsedTime;
  pfn_cuEventDestroy cuEventDestroy;
  pfn_cuGetErrorString cuGetErrorString;

  /* Persistent buffers */
  GpuBuf d_slots;
  GpuBuf d_ref_words;
  GpuBuf d_contig_starts;
  GpuBuf d_contig_lens;
  uint64_t map_slot_mask;
  int32_t map_seed_k;
  int32_t map_min_len;
  double map_similarity;

  GpuBuf d_read_words;
  GpuBuf d_read_starts;
  GpuBuf d_read_lens;
  GpuBuf d_map_out;

  GpuBuf d_sort_k0;
  GpuBuf d_sort_k1;
  GpuBuf d_sort_v0;
  GpuBuf d_sort_v1;
  GpuBuf d_sort_hists;
  GpuBuf d_sort_totals;
  GpuBuf d_sort_bases;

  GpuBuf d_iter_slots;
  GpuBuf d_iter_hits;

  size_t live_vram;
  size_t peak_vram;
} DriverState;

static DriverState g_st;

static double now_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
  if (!buf || cap == 0) return;
  va_list ap;
  va_start(ap, fmt);
  vsnprintf(buf, cap, fmt, ap);
  va_end(ap);
}

static const char *cu_err_str(CUresult r) {
  if (g_st.cuGetErrorString) {
    const char *s = NULL;
    if (g_st.cuGetErrorString(r, &s) == CUDA_SUCCESS && s) return s;
  }
  return "CUDA driver error";
}

static int load_sym(void *h, const char *name, void **dst, char *err,
                    size_t err_cap) {
  dlerror();
  void *p = dlsym(h, name);
  const char *e = dlerror();
  if (!p || e) {
    set_err(err, err_cap, "dlsym(%s) failed: %s", name, e ? e : "null");
    return -1;
  }
  *dst = p;
  return 0;
}

static void free_buf(GpuBuf *b) {
  if (b->ptr) {
    if (g_st.cuMemFree) g_st.cuMemFree(b->ptr);
    if (g_st.live_vram >= b->cap) {
      g_st.live_vram -= b->cap;
    } else {
      g_st.live_vram = 0;
    }
    b->ptr = 0;
    b->cap = 0;
  }
}

static int ensure_buf(GpuBuf *b, size_t bytes, char *err, size_t err_cap) {
  if (bytes == 0) bytes = 16;
  if (b->cap >= bytes && b->ptr != 0) return 0;
  free_buf(b);
  CUresult r = g_st.cuMemAlloc(&b->ptr, bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err, err_cap, "cuMemAlloc(%zu) failed: %s (%d)", bytes,
            cu_err_str(r), r);
    b->ptr = 0;
    b->cap = 0;
    return -1;
  }
  b->cap = bytes;
  g_st.live_vram += bytes;
  if (g_st.live_vram > g_st.peak_vram) g_st.peak_vram = g_st.live_vram;
  return 0;
}

int megahit_cuda_abi_version(void) { return MEGAHIT_CUDA_ABI_VERSION; }

int megahit_cuda_init(char *device_name, size_t name_cap, int *cc_major,
                      int *cc_minor, char *err_buf, size_t err_cap) {
  if (g_st.initialized) {
    if (device_name && name_cap > 0) {
      g_st.cuDeviceGetName(device_name, (int)name_cap, g_st.dev);
    }
    if (cc_major) {
      g_st.cuDeviceGetAttribute(
          cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_st.dev);
    }
    if (cc_minor) {
      g_st.cuDeviceGetAttribute(
          cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_st.dev);
    }
    return 0;
  }

  memset(&g_st, 0, sizeof(g_st));
  g_st.dl_cuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
  if (!g_st.dl_cuda) {
    set_err(err_buf, err_cap, "dlopen(libcuda.so.1) failed: %s", dlerror());
    return -1;
  }

  int ok = 0;
  ok |= load_sym(g_st.dl_cuda, "cuInit", (void **)&g_st.cuInit, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuDeviceGetCount",
                 (void **)&g_st.cuDeviceGetCount, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuDeviceGet", (void **)&g_st.cuDeviceGet,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuDeviceGetName",
                 (void **)&g_st.cuDeviceGetName, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuDeviceGetAttribute",
                 (void **)&g_st.cuDeviceGetAttribute, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuDevicePrimaryCtxRetain",
                 (void **)&g_st.cuDevicePrimaryCtxRetain, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuDevicePrimaryCtxRelease",
                 (void **)&g_st.cuDevicePrimaryCtxRelease, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuCtxSetCurrent",
                 (void **)&g_st.cuCtxSetCurrent, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuModuleLoadData",
                 (void **)&g_st.cuModuleLoadData, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuModuleUnload", (void **)&g_st.cuModuleUnload,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuModuleGetFunction",
                 (void **)&g_st.cuModuleGetFunction, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuMemAlloc_v2", (void **)&g_st.cuMemAlloc,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuMemFree_v2", (void **)&g_st.cuMemFree,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuMemcpyHtoD_v2", (void **)&g_st.cuMemcpyHtoD,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuMemcpyDtoH_v2", (void **)&g_st.cuMemcpyDtoH,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuLaunchKernel", (void **)&g_st.cuLaunchKernel,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuCtxSynchronize",
                 (void **)&g_st.cuCtxSynchronize, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuEventCreate", (void **)&g_st.cuEventCreate,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuEventRecord", (void **)&g_st.cuEventRecord,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuEventSynchronize",
                 (void **)&g_st.cuEventSynchronize, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuEventElapsedTime",
                 (void **)&g_st.cuEventElapsedTime, err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuEventDestroy_v2",
                 (void **)&g_st.cuEventDestroy, err_buf, err_cap);
  g_st.cuGetErrorString =
      (pfn_cuGetErrorString)dlsym(g_st.dl_cuda, "cuGetErrorString");

  if (ok != 0) {
    dlclose(g_st.dl_cuda);
    g_st.dl_cuda = NULL;
    return -1;
  }

  CUresult r = g_st.cuInit(0);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "cuInit failed: %s (%d)", cu_err_str(r), r);
    dlclose(g_st.dl_cuda);
    g_st.dl_cuda = NULL;
    return -1;
  }

  int count = 0;
  r = g_st.cuDeviceGetCount(&count);
  if (r != CUDA_SUCCESS || count <= 0) {
    set_err(err_buf, err_cap, "no CUDA devices available (count=%d, rc=%d)",
            count, r);
    dlclose(g_st.dl_cuda);
    g_st.dl_cuda = NULL;
    return -1;
  }

  r = g_st.cuDeviceGet(&g_st.dev, 0);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "cuDeviceGet(0) failed: %s (%d)", cu_err_str(r),
            r);
    dlclose(g_st.dl_cuda);
    g_st.dl_cuda = NULL;
    return -1;
  }

  r = g_st.cuDevicePrimaryCtxRetain(&g_st.ctx, g_st.dev);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "cuDevicePrimaryCtxRetain failed: %s (%d)",
            cu_err_str(r), r);
    dlclose(g_st.dl_cuda);
    g_st.dl_cuda = NULL;
    return -1;
  }

  r = g_st.cuCtxSetCurrent(g_st.ctx);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "cuCtxSetCurrent failed: %s (%d)", cu_err_str(r),
            r);
    g_st.cuDevicePrimaryCtxRelease(g_st.dev);
    dlclose(g_st.dl_cuda);
    g_st.dl_cuda = NULL;
    return -1;
  }

  r = g_st.cuModuleLoadData(&g_st.mod, kMegahitCudaFatbin);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "cuModuleLoadData failed: %s (%d)", cu_err_str(r),
            r);
    g_st.cuDevicePrimaryCtxRelease(g_st.dev);
    dlclose(g_st.dl_cuda);
    g_st.dl_cuda = NULL;
    return -1;
  }

  const char *fn_names[6] = {"k_map_reads",         "k_radix_hist",
                             "k_radix_scan_blocks", "k_radix_scan_digits",
                             "k_radix_scatter",     "k_iterate_filter"};
  CUfunction *fn_ptrs[6] = {
      &g_st.fn_map_reads,         &g_st.fn_radix_hist,
      &g_st.fn_radix_scan_blocks, &g_st.fn_radix_scan_digits,
      &g_st.fn_radix_scatter,     &g_st.fn_iterate_filter};
  for (int i = 0; i < 6; ++i) {
    r = g_st.cuModuleGetFunction(fn_ptrs[i], g_st.mod, fn_names[i]);
    if (r != CUDA_SUCCESS) {
      set_err(err_buf, err_cap, "cuModuleGetFunction(%s) failed: %s (%d)",
              fn_names[i], cu_err_str(r), r);
      g_st.cuModuleUnload(g_st.mod);
      g_st.cuDevicePrimaryCtxRelease(g_st.dev);
      dlclose(g_st.dl_cuda);
      g_st.dl_cuda = NULL;
      return -1;
    }
  }

  if (device_name && name_cap > 0) {
    g_st.cuDeviceGetName(device_name, (int)name_cap, g_st.dev);
  }
  if (cc_major) {
    g_st.cuDeviceGetAttribute(
        cc_major, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, g_st.dev);
  }
  if (cc_minor) {
    g_st.cuDeviceGetAttribute(
        cc_minor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, g_st.dev);
  }

  g_st.initialized = 1;
  return 0;
}

void megahit_cuda_shutdown(void) {
  if (!g_st.initialized) return;
  g_st.cuCtxSetCurrent(g_st.ctx);
  free_buf(&g_st.d_slots);
  free_buf(&g_st.d_ref_words);
  free_buf(&g_st.d_contig_starts);
  free_buf(&g_st.d_contig_lens);
  free_buf(&g_st.d_read_words);
  free_buf(&g_st.d_read_starts);
  free_buf(&g_st.d_read_lens);
  free_buf(&g_st.d_map_out);
  free_buf(&g_st.d_sort_k0);
  free_buf(&g_st.d_sort_k1);
  free_buf(&g_st.d_sort_v0);
  free_buf(&g_st.d_sort_v1);
  free_buf(&g_st.d_sort_hists);
  free_buf(&g_st.d_sort_totals);
  free_buf(&g_st.d_sort_bases);
  free_buf(&g_st.d_iter_slots);
  free_buf(&g_st.d_iter_hits);
  if (g_st.mod) g_st.cuModuleUnload(g_st.mod);
  if (g_st.ctx) g_st.cuDevicePrimaryCtxRelease(g_st.dev);
  if (g_st.dl_cuda) dlclose(g_st.dl_cuda);
  memset(&g_st, 0, sizeof(g_st));
}

int megahit_cuda_set_map_index(const MegahitSeedSlot *slots, uint64_t slot_cap,
                               int32_t seed_k, int32_t min_mapped_len,
                               double similarity, const uint32_t *ref_words,
                               uint64_t ref_word_count,
                               const uint64_t *contig_starts,
                               const uint32_t *contig_lens,
                               uint32_t num_contigs, MegahitGpuStats *out_stats,
                               char *err_buf, size_t err_cap) {
  if (!g_st.initialized) {
    set_err(err_buf, err_cap, "CUDA not initialized");
    return -1;
  }
  g_st.cuCtxSetCurrent(g_st.ctx);
  double t0 = now_ms();

  size_t slots_bytes = (size_t)slot_cap * sizeof(MegahitSeedSlot);
  size_t ref_bytes = (size_t)ref_word_count * sizeof(uint32_t);
  size_t starts_bytes = (size_t)num_contigs * sizeof(uint64_t);
  size_t lens_bytes = (size_t)num_contigs * sizeof(uint32_t);

  if (ensure_buf(&g_st.d_slots, slots_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_ref_words, ref_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_contig_starts, starts_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_contig_lens, lens_bytes, err_buf, err_cap) != 0) {
    return -1;
  }

  CUresult r = CUDA_SUCCESS;
  if (slots_bytes > 0) r = g_st.cuMemcpyHtoD(g_st.d_slots.ptr, slots, slots_bytes);
  if (r == CUDA_SUCCESS && ref_bytes > 0)
    r = g_st.cuMemcpyHtoD(g_st.d_ref_words.ptr, ref_words, ref_bytes);
  if (r == CUDA_SUCCESS && starts_bytes > 0)
    r = g_st.cuMemcpyHtoD(g_st.d_contig_starts.ptr, contig_starts, starts_bytes);
  if (r == CUDA_SUCCESS && lens_bytes > 0)
    r = g_st.cuMemcpyHtoD(g_st.d_contig_lens.ptr, contig_lens, lens_bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "index HtoD failed: %s (%d)", cu_err_str(r), r);
    return -1;
  }

  g_st.map_slot_mask = slot_cap - 1ULL;
  g_st.map_seed_k = seed_k;
  g_st.map_min_len = min_mapped_len;
  g_st.map_similarity = similarity;

  if (out_stats) {
    out_stats->upload_ms = now_ms() - t0;
    out_stats->kernel_ms = 0.0;
    out_stats->download_ms = 0.0;
    out_stats->items_processed = slot_cap;
    out_stats->peak_vram_bytes = g_st.peak_vram;
  }
  return 0;
}

int megahit_cuda_map_reads_batch(const uint32_t *read_words,
                                 uint64_t read_word_count,
                                 uint64_t base_offset_in_words,
                                 uint32_t fixed_read_len,
                                 const uint64_t *read_starts,
                                 const uint32_t *read_lens, uint64_t num_reads,
                                 MegahitGpuMapResult *out_results,
                                 MegahitGpuStats *out_stats, char *err_buf,
                                 size_t err_cap) {
  if (!g_st.initialized) {
    set_err(err_buf, err_cap, "CUDA not initialized");
    return -1;
  }
  if (num_reads == 0) return 0;
  g_st.cuCtxSetCurrent(g_st.ctx);

  double t0 = now_ms();
  size_t rw_bytes = (size_t)read_word_count * sizeof(uint32_t);
  size_t out_bytes = (size_t)num_reads * sizeof(MegahitGpuMapResult);

  if (ensure_buf(&g_st.d_read_words, rw_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_map_out, out_bytes, err_buf, err_cap) != 0) {
    return -1;
  }

  CUresult r = g_st.cuMemcpyHtoD(g_st.d_read_words.ptr, read_words, rw_bytes);
  CUdeviceptr d_rs = 0, d_rl = 0;
  if (r == CUDA_SUCCESS && fixed_read_len == 0) {
    size_t sb = (size_t)num_reads * sizeof(uint64_t);
    size_t lb = (size_t)num_reads * sizeof(uint32_t);
    if (ensure_buf(&g_st.d_read_starts, sb, err_buf, err_cap) != 0 ||
        ensure_buf(&g_st.d_read_lens, lb, err_buf, err_cap) != 0) {
      return -1;
    }
    r = g_st.cuMemcpyHtoD(g_st.d_read_starts.ptr, read_starts, sb);
    if (r == CUDA_SUCCESS)
      r = g_st.cuMemcpyHtoD(g_st.d_read_lens.ptr, read_lens, lb);
    d_rs = g_st.d_read_starts.ptr;
    d_rl = g_st.d_read_lens.ptr;
  }
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "map_reads HtoD failed: %s (%d)", cu_err_str(r),
            r);
    return -1;
  }
  double upload_ms = now_ms() - t0;

  CUevent ev0 = NULL, ev1 = NULL;
  g_st.cuEventCreate(&ev0, CU_EVENT_DEFAULT);
  g_st.cuEventCreate(&ev1, CU_EVENT_DEFAULT);

  unsigned int block = 256;
  unsigned int grid = (unsigned int)((num_reads + block - 1ULL) / block);
  void *params[15] = {
      &g_st.d_slots.ptr,     &g_st.map_slot_mask,   &g_st.map_seed_k,
      &g_st.map_min_len,     &g_st.map_similarity,  &g_st.d_ref_words.ptr,
      &g_st.d_contig_starts.ptr, &g_st.d_contig_lens.ptr,
      &g_st.d_read_words.ptr, &base_offset_in_words, &fixed_read_len,
      &d_rs,                 &d_rl,                 &num_reads,
      &g_st.d_map_out.ptr};

  g_st.cuEventRecord(ev0, NULL);
  r = g_st.cuLaunchKernel(g_st.fn_map_reads, grid, 1, 1, block, 1, 1, 0, NULL,
                          params, NULL);
  g_st.cuEventRecord(ev1, NULL);
  if (r == CUDA_SUCCESS) r = g_st.cuEventSynchronize(ev1);

  float kms = 0.0f;
  if (r == CUDA_SUCCESS) g_st.cuEventElapsedTime(&kms, ev0, ev1);
  g_st.cuEventDestroy(ev0);
  g_st.cuEventDestroy(ev1);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "k_map_reads failed: %s (%d)", cu_err_str(r), r);
    return -1;
  }

  double t1 = now_ms();
  r = g_st.cuMemcpyDtoH(out_results, g_st.d_map_out.ptr, out_bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "map_reads DtoH failed: %s (%d)", cu_err_str(r),
            r);
    return -1;
  }
  double download_ms = now_ms() - t1;

  if (out_stats) {
    out_stats->upload_ms = upload_ms;
    out_stats->kernel_ms = (double)kms;
    out_stats->download_ms = download_ms;
    out_stats->items_processed = num_reads;
    out_stats->peak_vram_bytes = g_st.peak_vram;
  }
  return 0;
}

int megahit_cuda_radix_sort_u64_kv(uint64_t *keys, uint64_t *vals, uint64_t n,
                                   int start_byte, int num_bytes,
                                   MegahitGpuStats *out_stats, char *err_buf,
                                   size_t err_cap) {
  if (!g_st.initialized) {
    set_err(err_buf, err_cap, "CUDA not initialized");
    return -1;
  }
  if (n <= 1 || num_bytes <= 0) return 0;
  g_st.cuCtxSetCurrent(g_st.ctx);

  const uint32_t tile = 256u * 8u;
  uint32_t num_blocks = (uint32_t)((n + tile - 1ULL) / tile);
  size_t kv_bytes = (size_t)n * sizeof(uint64_t);
  size_t hist_bytes = (size_t)256 * (size_t)num_blocks * sizeof(uint32_t);

  double t0 = now_ms();
  if (ensure_buf(&g_st.d_sort_k0, kv_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_sort_k1, kv_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_sort_v0, kv_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_sort_v1, kv_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_sort_hists, hist_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_sort_totals, 256 * sizeof(uint32_t), err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_sort_bases, 256 * sizeof(uint32_t), err_buf, err_cap) != 0) {
    return -1;
  }

  CUresult r = g_st.cuMemcpyHtoD(g_st.d_sort_k0.ptr, keys, kv_bytes);
  if (r == CUDA_SUCCESS)
    r = g_st.cuMemcpyHtoD(g_st.d_sort_v0.ptr, vals, kv_bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "radix_sort HtoD failed: %s (%d)", cu_err_str(r),
            r);
    return -1;
  }
  double upload_ms = now_ms() - t0;

  CUevent ev0 = NULL, ev1 = NULL;
  g_st.cuEventCreate(&ev0, CU_EVENT_DEFAULT);
  g_st.cuEventCreate(&ev1, CU_EVENT_DEFAULT);
  g_st.cuEventRecord(ev0, NULL);

  CUdeviceptr k_in = g_st.d_sort_k0.ptr, k_out = g_st.d_sort_k1.ptr;
  CUdeviceptr v_in = g_st.d_sort_v0.ptr, v_out = g_st.d_sort_v1.ptr;

  for (int p = 0; p < num_bytes; ++p) {
    int shift = (start_byte + p) * 8;
    void *p_hist[5] = {&k_in, &n, &shift, &num_blocks, &g_st.d_sort_hists.ptr};
    r = g_st.cuLaunchKernel(g_st.fn_radix_hist, num_blocks, 1, 1, 256, 1, 1, 0,
                            NULL, p_hist, NULL);
    if (r != CUDA_SUCCESS) break;

    void *p_scan_b[3] = {&g_st.d_sort_hists.ptr, &num_blocks,
                         &g_st.d_sort_totals.ptr};
    r = g_st.cuLaunchKernel(g_st.fn_radix_scan_blocks, 256, 1, 1, 256, 1, 1, 0,
                            NULL, p_scan_b, NULL);
    if (r != CUDA_SUCCESS) break;

    void *p_scan_d[2] = {&g_st.d_sort_totals.ptr, &g_st.d_sort_bases.ptr};
    r = g_st.cuLaunchKernel(g_st.fn_radix_scan_digits, 1, 1, 1, 256, 1, 1, 0,
                            NULL, p_scan_d, NULL);
    if (r != CUDA_SUCCESS) break;

    void *p_scat[9] = {&k_in,  &v_in,  &k_out, &v_out,
                       &n,     &shift, &num_blocks,
                       &g_st.d_sort_hists.ptr, &g_st.d_sort_bases.ptr};
    r = g_st.cuLaunchKernel(g_st.fn_radix_scatter, num_blocks, 1, 1, 256, 1, 1,
                            0, NULL, p_scat, NULL);
    if (r != CUDA_SUCCESS) break;

    CUdeviceptr tk = k_in;
    k_in = k_out;
    k_out = tk;
    CUdeviceptr tv = v_in;
    v_in = v_out;
    v_out = tv;
  }

  g_st.cuEventRecord(ev1, NULL);
  if (r == CUDA_SUCCESS) r = g_st.cuEventSynchronize(ev1);
  float kms = 0.0f;
  if (r == CUDA_SUCCESS) g_st.cuEventElapsedTime(&kms, ev0, ev1);
  g_st.cuEventDestroy(ev0);
  g_st.cuEventDestroy(ev1);

  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "radix_sort kernel failed: %s (%d)",
            cu_err_str(r), r);
    return -1;
  }

  double t1 = now_ms();
  r = g_st.cuMemcpyDtoH(keys, k_in, kv_bytes);
  if (r == CUDA_SUCCESS) r = g_st.cuMemcpyDtoH(vals, v_in, kv_bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "radix_sort DtoH failed: %s (%d)", cu_err_str(r),
            r);
    return -1;
  }
  double download_ms = now_ms() - t1;

  if (out_stats) {
    out_stats->upload_ms = upload_ms;
    out_stats->kernel_ms = (double)kms;
    out_stats->download_ms = download_ms;
    out_stats->items_processed = n;
    out_stats->peak_vram_bytes = g_st.peak_vram;
  }
  return 0;
}

int megahit_cuda_iterate_filter(const uint64_t *prefix_slots, uint64_t slot_cap,
                                uint32_t prefix_len, uint32_t k_plus_1,
                                uint32_t min_read_len,
                                const uint32_t *read_words,
                                uint64_t read_word_count,
                                uint64_t base_offset_in_words,
                                uint32_t fixed_read_len,
                                const uint64_t *read_starts,
                                const uint32_t *read_lens, uint64_t num_reads,
                                uint8_t *out_hits, MegahitGpuStats *out_stats,
                                char *err_buf, size_t err_cap) {
  if (!g_st.initialized) {
    set_err(err_buf, err_cap, "CUDA not initialized");
    return -1;
  }
  if (num_reads == 0) return 0;
  g_st.cuCtxSetCurrent(g_st.ctx);

  double t0 = now_ms();
  size_t slot_bytes = (size_t)slot_cap * sizeof(uint64_t);
  size_t rw_bytes = (size_t)read_word_count * sizeof(uint32_t);
  size_t hit_bytes = (size_t)num_reads * sizeof(uint8_t);

  if (ensure_buf(&g_st.d_iter_slots, slot_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_read_words, rw_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_iter_hits, hit_bytes, err_buf, err_cap) != 0) {
    return -1;
  }

  CUresult r = g_st.cuMemcpyHtoD(g_st.d_iter_slots.ptr, prefix_slots, slot_bytes);
  if (r == CUDA_SUCCESS)
    r = g_st.cuMemcpyHtoD(g_st.d_read_words.ptr, read_words, rw_bytes);
  CUdeviceptr d_rs = 0, d_rl = 0;
  if (r == CUDA_SUCCESS && fixed_read_len == 0) {
    size_t sb = (size_t)num_reads * sizeof(uint64_t);
    size_t lb = (size_t)num_reads * sizeof(uint32_t);
    if (ensure_buf(&g_st.d_read_starts, sb, err_buf, err_cap) != 0 ||
        ensure_buf(&g_st.d_read_lens, lb, err_buf, err_cap) != 0) {
      return -1;
    }
    r = g_st.cuMemcpyHtoD(g_st.d_read_starts.ptr, read_starts, sb);
    if (r == CUDA_SUCCESS)
      r = g_st.cuMemcpyHtoD(g_st.d_read_lens.ptr, read_lens, lb);
    d_rs = g_st.d_read_starts.ptr;
    d_rl = g_st.d_read_lens.ptr;
  }
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "iterate_filter HtoD failed: %s (%d)",
            cu_err_str(r), r);
    return -1;
  }
  double upload_ms = now_ms() - t0;

  CUevent ev0 = NULL, ev1 = NULL;
  g_st.cuEventCreate(&ev0, CU_EVENT_DEFAULT);
  g_st.cuEventCreate(&ev1, CU_EVENT_DEFAULT);

  uint64_t slot_mask = slot_cap - 1ULL;
  unsigned int block = 256;
  unsigned int grid = (unsigned int)((num_reads + block - 1ULL) / block);
  void *params[12] = {&g_st.d_iter_slots.ptr, &slot_mask,
                      &prefix_len,            &k_plus_1,
                      &min_read_len,          &g_st.d_read_words.ptr,
                      &base_offset_in_words,  &fixed_read_len,
                      &d_rs,                  &d_rl,
                      &num_reads,             &g_st.d_iter_hits.ptr};

  g_st.cuEventRecord(ev0, NULL);
  r = g_st.cuLaunchKernel(g_st.fn_iterate_filter, grid, 1, 1, block, 1, 1, 0,
                          NULL, params, NULL);
  g_st.cuEventRecord(ev1, NULL);
  if (r == CUDA_SUCCESS) r = g_st.cuEventSynchronize(ev1);
  float kms = 0.0f;
  if (r == CUDA_SUCCESS) g_st.cuEventElapsedTime(&kms, ev0, ev1);
  g_st.cuEventDestroy(ev0);
  g_st.cuEventDestroy(ev1);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "k_iterate_filter failed: %s (%d)", cu_err_str(r),
            r);
    return -1;
  }

  double t1 = now_ms();
  r = g_st.cuMemcpyDtoH(out_hits, g_st.d_iter_hits.ptr, hit_bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "iterate_filter DtoH failed: %s (%d)",
            cu_err_str(r), r);
    return -1;
  }
  double download_ms = now_ms() - t1;

  if (out_stats) {
    out_stats->upload_ms = upload_ms;
    out_stats->kernel_ms = (double)kms;
    out_stats->download_ms = download_ms;
    out_stats->items_processed = num_reads;
    out_stats->peak_vram_bytes = g_st.peak_vram;
  }
  return 0;
}
