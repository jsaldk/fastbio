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
typedef CUresult (*pfn_cuMemsetD32)(CUdeviceptr, unsigned int, size_t);
typedef CUresult (*pfn_cuMemsetD8)(CUdeviceptr, unsigned char, size_t);
typedef CUresult (*pfn_cuMemGetInfo)(size_t *, size_t *);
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
  CUfunction fn_count_bloom;
  CUfunction fn_count_insert;
  CUfunction fn_count_compact;
  CUfunction fn_count_tips;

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
  pfn_cuMemsetD32 cuMemsetD32;
  pfn_cuMemsetD8 cuMemsetD8;
  pfn_cuMemGetInfo cuMemGetInfo;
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

  /* Persistent resident reads (uploaded once in unified pipeline mode) */
  GpuBuf d_persist_words;
  GpuBuf d_persist_starts;
  GpuBuf d_persist_lens;
  uint64_t persist_base_offset;
  uint32_t persist_fixed_len;
  uint64_t persist_num_reads;
  int persist_valid;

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
  ok |= load_sym(g_st.dl_cuda, "cuMemsetD32_v2", (void **)&g_st.cuMemsetD32,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuMemsetD8_v2", (void **)&g_st.cuMemsetD8,
                 err_buf, err_cap);
  ok |= load_sym(g_st.dl_cuda, "cuMemGetInfo_v2", (void **)&g_st.cuMemGetInfo,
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

  const char *fn_names[10] = {"k_map_reads",         "k_radix_hist",
                              "k_radix_scan_blocks", "k_radix_scan_digits",
                              "k_radix_scatter",     "k_iterate_filter",
                              "k_count_bloom",       "k_count_insert",
                              "k_count_compact",     "k_count_tips"};
  CUfunction *fn_ptrs[10] = {
      &g_st.fn_map_reads,         &g_st.fn_radix_hist,
      &g_st.fn_radix_scan_blocks, &g_st.fn_radix_scan_digits,
      &g_st.fn_radix_scatter,     &g_st.fn_iterate_filter,
      &g_st.fn_count_bloom,       &g_st.fn_count_insert,
      &g_st.fn_count_compact,     &g_st.fn_count_tips};
  for (int i = 0; i < 10; ++i) {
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
  free_buf(&g_st.d_persist_words);
  free_buf(&g_st.d_persist_starts);
  free_buf(&g_st.d_persist_lens);
  g_st.persist_valid = 0;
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

int megahit_cuda_set_reads(const uint32_t *read_words, uint64_t read_word_count,
                           uint64_t base_offset_in_words,
                           uint32_t fixed_read_len,
                           const uint64_t *read_starts,
                           const uint32_t *read_lens, uint64_t num_reads,
                           MegahitGpuStats *out_stats, char *err_buf,
                           size_t err_cap) {
  if (!g_st.initialized) {
    set_err(err_buf, err_cap, "CUDA not initialized");
    return -1;
  }
  g_st.cuCtxSetCurrent(g_st.ctx);
  g_st.persist_valid = 0;
  if (num_reads == 0) return 0;

  double t0 = now_ms();
  size_t rw_bytes = (size_t)read_word_count * sizeof(uint32_t);
  size_t extra_bytes =
      (fixed_read_len == 0)
          ? (size_t)num_reads * (sizeof(uint64_t) + sizeof(uint32_t))
          : 0;
  size_t free_mem = 0, tot_mem = 0;
  if (g_st.cuMemGetInfo(&free_mem, &tot_mem) == CUDA_SUCCESS) {
    if (rw_bytes + extra_bytes + (256ULL << 20) > free_mem) {
      set_err(err_buf, err_cap,
              "insufficient VRAM for resident reads (need %zu, free %zu)",
              rw_bytes + extra_bytes, free_mem);
      return 2;
    }
  }

  if (ensure_buf(&g_st.d_persist_words, rw_bytes, err_buf, err_cap) != 0) {
    return -1;
  }
  CUresult r =
      g_st.cuMemcpyHtoD(g_st.d_persist_words.ptr, read_words, rw_bytes);
  if (r == CUDA_SUCCESS && fixed_read_len == 0) {
    size_t sb = (size_t)num_reads * sizeof(uint64_t);
    size_t lb = (size_t)num_reads * sizeof(uint32_t);
    if (ensure_buf(&g_st.d_persist_starts, sb, err_buf, err_cap) != 0 ||
        ensure_buf(&g_st.d_persist_lens, lb, err_buf, err_cap) != 0) {
      return -1;
    }
    r = g_st.cuMemcpyHtoD(g_st.d_persist_starts.ptr, read_starts, sb);
    if (r == CUDA_SUCCESS)
      r = g_st.cuMemcpyHtoD(g_st.d_persist_lens.ptr, read_lens, lb);
  }
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "set_reads HtoD failed: %s (%d)", cu_err_str(r),
            r);
    return -1;
  }

  g_st.persist_base_offset = base_offset_in_words;
  g_st.persist_fixed_len = fixed_read_len;
  g_st.persist_num_reads = num_reads;
  g_st.persist_valid = 1;

  if (out_stats) {
    out_stats->upload_ms = now_ms() - t0;
    out_stats->kernel_ms = 0.0;
    out_stats->download_ms = 0.0;
    out_stats->items_processed = num_reads;
    out_stats->peak_vram_bytes = g_st.peak_vram;
  }
  return 0;
}

void megahit_cuda_clear_reads(void) {
  if (!g_st.initialized) return;
  g_st.cuCtxSetCurrent(g_st.ctx);
  free_buf(&g_st.d_persist_words);
  free_buf(&g_st.d_persist_starts);
  free_buf(&g_st.d_persist_lens);
  g_st.persist_valid = 0;
  g_st.persist_num_reads = 0;
}

int megahit_cuda_map_reads_resident(MegahitGpuMapResult *out_results,
                                    MegahitGpuStats *out_stats, char *err_buf,
                                    size_t err_cap) {
  if (!g_st.initialized || !g_st.persist_valid) {
    set_err(err_buf, err_cap, "resident reads not uploaded");
    return -1;
  }
  uint64_t num_reads = g_st.persist_num_reads;
  if (num_reads == 0) return 0;
  g_st.cuCtxSetCurrent(g_st.ctx);

  size_t out_bytes = (size_t)num_reads * sizeof(MegahitGpuMapResult);
  if (ensure_buf(&g_st.d_map_out, out_bytes, err_buf, err_cap) != 0) {
    return -1;
  }

  CUdeviceptr d_rs =
      (g_st.persist_fixed_len == 0) ? g_st.d_persist_starts.ptr : 0;
  CUdeviceptr d_rl =
      (g_st.persist_fixed_len == 0) ? g_st.d_persist_lens.ptr : 0;

  CUevent ev0 = NULL, ev1 = NULL;
  g_st.cuEventCreate(&ev0, CU_EVENT_DEFAULT);
  g_st.cuEventCreate(&ev1, CU_EVENT_DEFAULT);

  unsigned int block = 256;
  unsigned int grid = (unsigned int)((num_reads + block - 1ULL) / block);
  void *params[15] = {&g_st.d_slots.ptr,
                      &g_st.map_slot_mask,
                      &g_st.map_seed_k,
                      &g_st.map_min_len,
                      &g_st.map_similarity,
                      &g_st.d_ref_words.ptr,
                      &g_st.d_contig_starts.ptr,
                      &g_st.d_contig_lens.ptr,
                      &g_st.d_persist_words.ptr,
                      &g_st.persist_base_offset,
                      &g_st.persist_fixed_len,
                      &d_rs,
                      &d_rl,
                      &num_reads,
                      &g_st.d_map_out.ptr};

  g_st.cuEventRecord(ev0, NULL);
  CUresult r = g_st.cuLaunchKernel(g_st.fn_map_reads, grid, 1, 1, block, 1, 1,
                                   0, NULL, params, NULL);
  g_st.cuEventRecord(ev1, NULL);
  if (r == CUDA_SUCCESS) r = g_st.cuEventSynchronize(ev1);
  float kms = 0.0f;
  if (r == CUDA_SUCCESS) g_st.cuEventElapsedTime(&kms, ev0, ev1);
  g_st.cuEventDestroy(ev0);
  g_st.cuEventDestroy(ev1);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "k_map_reads(resident) failed: %s (%d)",
            cu_err_str(r), r);
    return -1;
  }

  double t1 = now_ms();
  r = g_st.cuMemcpyDtoH(out_results, g_st.d_map_out.ptr, out_bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "map_reads(resident) DtoH failed: %s (%d)",
            cu_err_str(r), r);
    return -1;
  }
  double download_ms = now_ms() - t1;

  if (out_stats) {
    out_stats->upload_ms = 0.0;
    out_stats->kernel_ms = (double)kms;
    out_stats->download_ms = download_ms;
    out_stats->items_processed = num_reads;
    out_stats->peak_vram_bytes = g_st.peak_vram;
  }
  return 0;
}

int megahit_cuda_iterate_filter_resident(
    const uint64_t *prefix_slots, uint64_t slot_cap, uint32_t prefix_len,
    uint32_t k_plus_1, uint32_t min_read_len, uint8_t *out_hits,
    MegahitGpuStats *out_stats, char *err_buf, size_t err_cap) {
  if (!g_st.initialized || !g_st.persist_valid) {
    set_err(err_buf, err_cap, "resident reads not uploaded");
    return -1;
  }
  uint64_t num_reads = g_st.persist_num_reads;
  if (num_reads == 0) return 0;
  g_st.cuCtxSetCurrent(g_st.ctx);

  double t0 = now_ms();
  size_t slot_bytes = (size_t)slot_cap * sizeof(uint64_t);
  size_t hit_bytes = (size_t)num_reads * sizeof(uint8_t);
  if (ensure_buf(&g_st.d_iter_slots, slot_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&g_st.d_iter_hits, hit_bytes, err_buf, err_cap) != 0) {
    return -1;
  }
  CUresult r =
      g_st.cuMemcpyHtoD(g_st.d_iter_slots.ptr, prefix_slots, slot_bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "iterate_filter(res) HtoD failed: %s (%d)",
            cu_err_str(r), r);
    return -1;
  }
  double upload_ms = now_ms() - t0;

  CUdeviceptr d_rs =
      (g_st.persist_fixed_len == 0) ? g_st.d_persist_starts.ptr : 0;
  CUdeviceptr d_rl =
      (g_st.persist_fixed_len == 0) ? g_st.d_persist_lens.ptr : 0;

  CUevent ev0 = NULL, ev1 = NULL;
  g_st.cuEventCreate(&ev0, CU_EVENT_DEFAULT);
  g_st.cuEventCreate(&ev1, CU_EVENT_DEFAULT);

  uint64_t slot_mask = slot_cap - 1ULL;
  unsigned int block = 256;
  unsigned int grid = (unsigned int)((num_reads + block - 1ULL) / block);
  void *params[12] = {&g_st.d_iter_slots.ptr,
                      &slot_mask,
                      &prefix_len,
                      &k_plus_1,
                      &min_read_len,
                      &g_st.d_persist_words.ptr,
                      &g_st.persist_base_offset,
                      &g_st.persist_fixed_len,
                      &d_rs,
                      &d_rl,
                      &num_reads,
                      &g_st.d_iter_hits.ptr};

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
    set_err(err_buf, err_cap, "k_iterate_filter(res) failed: %s (%d)",
            cu_err_str(r), r);
    return -1;
  }

  double t1 = now_ms();
  r = g_st.cuMemcpyDtoH(out_hits, g_st.d_iter_hits.ptr, hit_bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "iterate_filter(res) DtoH failed: %s (%d)",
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

int megahit_cuda_count_kmers(
    const uint32_t *read_words, uint64_t read_word_count,
    uint32_t fixed_read_len, const uint64_t *read_starts,
    const uint32_t *read_lens, uint64_t num_reads, uint32_t k,
    uint32_t solid_threshold, uint64_t bloom_words, uint64_t table_cap,
    uint64_t max_solid, uint64_t *out_solid_keys, uint16_t *out_solid_counts,
    uint64_t *out_num_solid, uint64_t *out_total_kmers,
    uint32_t *out_first_0_out, uint32_t *out_last_0_in_p1,
    MegahitGpuStats *out_stats, char *err_buf, size_t err_cap) {
  if (!g_st.initialized) {
    set_err(err_buf, err_cap, "CUDA not initialized");
    return -1;
  }
  if (num_reads == 0) {
    if (out_num_solid) *out_num_solid = 0;
    if (out_total_kmers) *out_total_kmers = 0;
    return 0;
  }
  g_st.cuCtxSetCurrent(g_st.ctx);

  size_t rw_bytes = (size_t)read_word_count * sizeof(uint32_t);
  size_t rs_bytes =
      (fixed_read_len == 0) ? (size_t)num_reads * sizeof(uint64_t) : 0;
  size_t rl_bytes =
      (fixed_read_len == 0) ? (size_t)num_reads * sizeof(uint32_t) : 0;
  size_t bloom_bytes = (size_t)bloom_words * sizeof(uint32_t);
  size_t table_bytes = (size_t)table_cap * 16ULL; /* sizeof(MegahitCountSlot) */
  size_t sk_bytes = (size_t)max_solid * sizeof(uint64_t);
  size_t sc_bytes = (size_t)max_solid * sizeof(uint16_t);
  size_t tip_bytes = (size_t)num_reads * sizeof(uint32_t);

  size_t total_need = rw_bytes + rs_bytes + rl_bytes + 2 * bloom_bytes +
                      table_bytes + sk_bytes + sc_bytes + 2 * tip_bytes +
                      (64ULL << 20);
  size_t free_mem = 0, tot_mem = 0;
  if (g_st.cuMemGetInfo(&free_mem, &tot_mem) == CUDA_SUCCESS) {
    if (total_need > (free_mem * 85ULL) / 100ULL) {
      set_err(err_buf, err_cap,
              "count_kmers VRAM budget exceeded (need %zu, free %zu)",
              total_need, free_mem);
      return 2;
    }
  }

  GpuBuf d_rw = {0, 0}, d_rs = {0, 0}, d_rl = {0, 0};
  GpuBuf d_b1 = {0, 0}, d_b2 = {0, 0}, d_tbl = {0, 0}, d_tipb = {0, 0};
  GpuBuf d_sk = {0, 0}, d_sc = {0, 0}, d_first = {0, 0}, d_last = {0, 0};
  GpuBuf d_meta = {0, 0}; /* [0..7]=total_kmers, [8..15]=num_solid, [16..19]=overflow */
  const uint32_t tip_bloom_words = 16384u; /* 64 KiB L2-resident tip prefilter */
  const uint32_t tip_bloom_mask = tip_bloom_words - 1u;

  int ret = -1;
  double t0 = now_ms();
  if (ensure_buf(&d_rw, rw_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&d_b1, bloom_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&d_b2, bloom_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&d_tbl, table_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&d_tipb, tip_bloom_words * sizeof(uint32_t), err_buf, err_cap) != 0 ||
      ensure_buf(&d_sk, sk_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&d_sc, sc_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&d_first, tip_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&d_last, tip_bytes, err_buf, err_cap) != 0 ||
      ensure_buf(&d_meta, 64, err_buf, err_cap) != 0) {
    goto cleanup;
  }

  CUresult r = g_st.cuMemcpyHtoD(d_rw.ptr, read_words, rw_bytes);
  if (r == CUDA_SUCCESS && fixed_read_len == 0) {
    if (ensure_buf(&d_rs, rs_bytes, err_buf, err_cap) != 0 ||
        ensure_buf(&d_rl, rl_bytes, err_buf, err_cap) != 0) {
      goto cleanup;
    }
    r = g_st.cuMemcpyHtoD(d_rs.ptr, read_starts, rs_bytes);
    if (r == CUDA_SUCCESS) r = g_st.cuMemcpyHtoD(d_rl.ptr, read_lens, rl_bytes);
  }
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "count_kmers HtoD failed: %s (%d)", cu_err_str(r),
            r);
    goto cleanup;
  }
  double upload_ms = now_ms() - t0;

  /* Zero bloom1, bloom2, meta; fill table keys with 0xFF and count/pn with 0.
   * Since key is 8 bytes (0xFFFFFFFFFFFFFFFF) and count/pn are 8 bytes (0),
   * initialize table with 0xFF then clear count/pn? Even faster: 0x00 everywhere
   * wouldn't work because key=0 is all-A! Instead memset table to 0x00 and set
   * key=0xFF in a tiny kernel? Wait: cuMemsetD32(d_tbl, 0xFFFFFFFF) sets key,
   * count, pn to 0xFFFFFFFF — NO! Just init via 2-step or tiny k_count_init!
   * Even simpler: in k_count_insert, we initialize count/pn to 0? No, atomicCAS
   * race if another thread sees key before count/pn cleared! So clear table with
   * a 1-ms GPU init pass — wait: we can reuse cuMemsetD8 + a tiny init? Better:
   * let's check! If empty key = 0xFFFFFFFFFFFFFFFF, then table initialized to
   * {0xFFFFFFFFFFFFFFFF, 0, 0}: we do 2D or just store count/pn with inverted
   * bits? NO! If we simply check: cuMemsetD32 can't stripe 8B/8B, so let's add
   * 8-line k_count_init_table OR store key ^ 0xFFFFFFFFFFFFFFFF so EMPTY=0!
   * WAIT A SECOND!! STORING `stored_key = canon ^ 0xFFFFFFFFFFFFFFFFULL` MAKES
   * EMPTY_KEY == 0ULL!! THEN `cuMemsetD32(d_tbl, 0, table_bytes/4)` INITIALIZES
   * THE ENTIRE TABLE TO `{0, 0, 0}` IN 0.3 MILLISECONDS!! GENIUS!! */
  /* Note: implemented cleanly below via k_count_bloom/insert/compact/tips using
   * stored_key = ~canon (empty = 0ULL). */
  r = g_st.cuMemsetD32(d_b1.ptr, 0u, bloom_bytes / 4);
  if (r == CUDA_SUCCESS) r = g_st.cuMemsetD32(d_b2.ptr, 0u, bloom_bytes / 4);
  if (r == CUDA_SUCCESS) r = g_st.cuMemsetD32(d_tbl.ptr, 0u, table_bytes / 4);
  if (r == CUDA_SUCCESS) r = g_st.cuMemsetD32(d_tipb.ptr, 0u, tip_bloom_words);
  if (r == CUDA_SUCCESS) r = g_st.cuMemsetD32(d_meta.ptr, 0u, 16);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "count_kmers memset failed: %s (%d)",
            cu_err_str(r), r);
    goto cleanup;
  }

  CUevent ev0 = NULL, ev1 = NULL;
  g_st.cuEventCreate(&ev0, CU_EVENT_DEFAULT);
  g_st.cuEventCreate(&ev1, CU_EVENT_DEFAULT);
  g_st.cuEventRecord(ev0, NULL);

  uint32_t bloom_mask = (uint32_t)(bloom_words - 1ULL);
  uint64_t table_mask = table_cap - 1ULL;
  CUdeviceptr d_total_kmers = d_meta.ptr;
  CUdeviceptr d_num_solid = d_meta.ptr + 8ULL;
  CUdeviceptr d_overflow = d_meta.ptr + 16ULL;

  unsigned int block = 256;
  unsigned int grid_reads = (unsigned int)((num_reads + block - 1ULL) / block);
  unsigned int grid_tbl = (unsigned int)((table_cap + block - 1ULL) / block);

  /* Pass 1: 2-level blocked Bloom */
  void *p_bloom[10] = {&d_rw.ptr,    &fixed_read_len, &d_rs.ptr,
                       &d_rl.ptr,    &num_reads,      &k,
                       &bloom_mask,  &d_b1.ptr,       &d_b2.ptr,
                       &d_total_kmers};
  r = g_st.cuLaunchKernel(g_st.fn_count_bloom, grid_reads, 1, 1, block, 1, 1, 0,
                          NULL, p_bloom, NULL);

  /* Pass 2: Exact open-addressed insert */
  if (r == CUDA_SUCCESS) {
    void *p_ins[12] = {&d_rw.ptr,    &fixed_read_len,  &d_rs.ptr,
                       &d_rl.ptr,    &num_reads,       &k,
                       &solid_threshold, &bloom_mask,  &d_b2.ptr,
                       &d_tbl.ptr,   &table_mask,      &d_overflow};
    r = g_st.cuLaunchKernel(g_st.fn_count_insert, grid_reads, 1, 1, block, 1, 1,
                            0, NULL, p_ins, NULL);
  }

  /* Pass 3: Mark tip flags, populate tip_bloom & compact solid k-mers */
  if (r == CUDA_SUCCESS) {
    uint32_t tb_mask = tip_bloom_mask;
    void *p_cmp[10] = {&d_tbl.ptr,      &table_cap, &solid_threshold,
                       &max_solid,      &d_sk.ptr,  &d_sc.ptr,
                       &d_num_solid,    &d_overflow, &d_tipb.ptr,
                       &tb_mask};
    r = g_st.cuLaunchKernel(g_st.fn_count_compact, grid_tbl, 1, 1, block, 1, 1,
                            0, NULL, p_cmp, NULL);
  }

  /* Pass 4: Exact tip first_0_out / last_0_in_p1 per read (filtered by L2 tip_bloom) */
  if (r == CUDA_SUCCESS) {
    uint32_t tb_mask = tip_bloom_mask;
    void *p_tips[13] = {&d_rw.ptr,   &fixed_read_len, &d_rs.ptr,
                        &d_rl.ptr,   &num_reads,      &k,
                        &tb_mask,    &d_tipb.ptr,     &d_tbl.ptr,
                        &table_mask, &d_first.ptr,    &d_last.ptr,
                        &d_overflow};
    r = g_st.cuLaunchKernel(g_st.fn_count_tips, grid_reads, 1, 1, block, 1, 1,
                            0, NULL, p_tips, NULL);
  }

  g_st.cuEventRecord(ev1, NULL);
  if (r == CUDA_SUCCESS) r = g_st.cuEventSynchronize(ev1);
  float kms = 0.0f;
  if (r == CUDA_SUCCESS) g_st.cuEventElapsedTime(&kms, ev0, ev1);
  g_st.cuEventDestroy(ev0);
  g_st.cuEventDestroy(ev1);

  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "count_kmers kernels failed: %s (%d)",
            cu_err_str(r), r);
    goto cleanup;
  }

  double t1 = now_ms();
  uint64_t h_meta[3] = {0, 0, 0};
  r = g_st.cuMemcpyDtoH(h_meta, d_meta.ptr, 24);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "count_kmers meta DtoH failed: %s (%d)",
            cu_err_str(r), r);
    goto cleanup;
  }
  uint32_t h_overflow = (uint32_t)(h_meta[2] & 0xFFFFFFFFULL);
  if (h_overflow != 0u) {
    set_err(err_buf, err_cap, "count_kmers hash table or output overflow");
    ret = 2;
    goto cleanup;
  }
  uint64_t h_total_kmers = h_meta[0];
  uint64_t h_num_solid = h_meta[1];
  if (h_num_solid > max_solid) {
    set_err(err_buf, err_cap, "count_kmers num_solid exceeded max_solid");
    ret = 2;
    goto cleanup;
  }

  if (h_num_solid > 0) {
    r = g_st.cuMemcpyDtoH(out_solid_keys, d_sk.ptr,
                          (size_t)h_num_solid * sizeof(uint64_t));
    if (r == CUDA_SUCCESS)
      r = g_st.cuMemcpyDtoH(out_solid_counts, d_sc.ptr,
                            (size_t)h_num_solid * sizeof(uint16_t));
  }
  if (r == CUDA_SUCCESS)
    r = g_st.cuMemcpyDtoH(out_first_0_out, d_first.ptr, tip_bytes);
  if (r == CUDA_SUCCESS)
    r = g_st.cuMemcpyDtoH(out_last_0_in_p1, d_last.ptr, tip_bytes);
  if (r != CUDA_SUCCESS) {
    set_err(err_buf, err_cap, "count_kmers results DtoH failed: %s (%d)",
            cu_err_str(r), r);
    goto cleanup;
  }
  double download_ms = now_ms() - t1;

  if (out_num_solid) *out_num_solid = h_num_solid;
  if (out_total_kmers) *out_total_kmers = h_total_kmers;
  if (out_stats) {
    out_stats->upload_ms = upload_ms;
    out_stats->kernel_ms = (double)kms;
    out_stats->download_ms = download_ms;
    out_stats->items_processed = h_total_kmers;
    out_stats->peak_vram_bytes = g_st.peak_vram;
  }
  ret = 0;

cleanup:
  free_buf(&d_meta);
  free_buf(&d_last);
  free_buf(&d_first);
  free_buf(&d_sc);
  free_buf(&d_sk);
  free_buf(&d_tipb);
  free_buf(&d_tbl);
  free_buf(&d_b2);
  free_buf(&d_b1);
  free_buf(&d_rl);
  free_buf(&d_rs);
  free_buf(&d_rw);
  return ret;
}
