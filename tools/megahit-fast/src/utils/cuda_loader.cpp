/*
 *  MEGAHIT-fast dynamic CUDA loader (zero link-time CUDA dependency)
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

#include "utils/cuda_loader.h"

#include <dlfcn.h>
#include <limits.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <vector>

#include "utils/utils.h"

namespace megahit_cuda {

namespace {

std::string GetExeDir() {
  char buf[PATH_MAX];
  ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n <= 0) {
    return ".";
  }
  buf[n] = '\0';
  std::string path(buf);
  auto slash = path.find_last_of('/');
  if (slash == std::string::npos) {
    return ".";
  }
  return path.substr(0, slash);
}

std::vector<std::string> CandidateLibPaths() {
  std::vector<std::string> out;
  const char *env_lib = std::getenv("MEGAHIT_FAST_CUDA_LIB");
  if (env_lib != nullptr && env_lib[0] != '\0') {
    out.emplace_back(env_lib);
  }
  std::string dir = GetExeDir();
  out.push_back(dir + "/libmegahit_fast_cuda.so");
  out.push_back(dir + "/../lib/libmegahit_fast_cuda.so");
  out.push_back(dir + "/libmegahit_fast_cuda_cu12.so");
  out.push_back(dir + "/../lib/libmegahit_fast_cuda_cu12.so");
  return out;
}

struct LoaderState {
  bool attempted{false};
  void *dl_handle{nullptr};
  CudaApi api;
  std::string last_error;

  ~LoaderState() {
    if (api.loaded && api.shutdown != nullptr) {
      api.shutdown();
    }
    if (dl_handle != nullptr) {
      dlclose(dl_handle);
      dl_handle = nullptr;
    }
  }
};

LoaderState &State() {
  static LoaderState st;
  return st;
}

template <typename Fn>
bool LoadSym(void *h, const char *name, Fn *out, std::string *err) {
  dlerror();
  void *sym = dlsym(h, name);
  const char *e = dlerror();
  if (e != nullptr || sym == nullptr) {
    *err = std::string("missing symbol ") + name + (e ? (std::string(": ") + e) : "");
    return false;
  }
  *out = reinterpret_cast<Fn>(sym);
  return true;
}

bool TryLoadOnce(std::string *err_out) {
  LoaderState &st = State();
  if (st.attempted) {
    if (!st.api.loaded && err_out) {
      *err_out = st.last_error;
    }
    return st.api.loaded;
  }
  st.attempted = true;

  auto candidates = CandidateLibPaths();
  std::string errors;
  for (const auto &path : candidates) {
    if (access(path.c_str(), R_OK) != 0) {
      if (!errors.empty()) errors += "; ";
      errors += path + " (not found)";
      continue;
    }
    void *h = dlopen(path.c_str(), RTLD_LAZY | RTLD_LOCAL);
    if (!h) {
      const char *de = dlerror();
      if (!errors.empty()) errors += "; ";
      errors += path + " (dlopen: " + (de ? de : "unknown") + ")";
      continue;
    }
    CudaApi tmp;
    std::string sym_err;
    bool ok =
        LoadSym(h, "megahit_cuda_abi_version", &tmp.abi_version, &sym_err) &&
        LoadSym(h, "megahit_cuda_init", &tmp.init, &sym_err) &&
        LoadSym(h, "megahit_cuda_shutdown", &tmp.shutdown, &sym_err) &&
        LoadSym(h, "megahit_cuda_set_map_index", &tmp.set_map_index, &sym_err) &&
        LoadSym(h, "megahit_cuda_map_reads_batch", &tmp.map_reads_batch,
                &sym_err) &&
        LoadSym(h, "megahit_cuda_radix_sort_u64_kv", &tmp.radix_sort_u64_kv,
                &sym_err) &&
        LoadSym(h, "megahit_cuda_iterate_filter", &tmp.iterate_filter,
                &sym_err) &&
        LoadSym(h, "megahit_cuda_set_reads", &tmp.set_reads, &sym_err) &&
        LoadSym(h, "megahit_cuda_clear_reads", &tmp.clear_reads, &sym_err) &&
        LoadSym(h, "megahit_cuda_map_reads_resident", &tmp.map_reads_resident,
                &sym_err) &&
        LoadSym(h, "megahit_cuda_iterate_filter_resident",
                &tmp.iterate_filter_resident, &sym_err) &&
        LoadSym(h, "megahit_cuda_count_kmers", &tmp.count_kmers, &sym_err);
    if (!ok) {
      dlclose(h);
      if (!errors.empty()) errors += "; ";
      errors += path + " (" + sym_err + ")";
      continue;
    }
    if (tmp.abi_version() != MEGAHIT_CUDA_ABI_VERSION) {
      dlclose(h);
      if (!errors.empty()) errors += "; ";
      errors += path + " (ABI mismatch)";
      continue;
    }
    char dev_name[256] = {0};
    char init_err[512] = {0};
    int cc_maj = 0, cc_min = 0;
    int rc = tmp.init(dev_name, sizeof(dev_name), &cc_maj, &cc_min, init_err,
                      sizeof(init_err));
    if (rc != 0) {
      dlclose(h);
      if (!errors.empty()) errors += "; ";
      errors += path + " (init failed: " +
                (init_err[0] ? std::string(init_err) : std::string("rc=") + std::to_string(rc)) +
                ")";
      continue;
    }
    tmp.loaded = true;
    tmp.lib_path = path;
    tmp.device_name = dev_name;
    tmp.cc_major = cc_maj;
    tmp.cc_minor = cc_min;
    st.dl_handle = h;
    st.api = tmp;
    return true;
  }

  st.last_error = errors.empty() ? "no CUDA library candidates found" : errors;
  if (err_out) {
    *err_out = st.last_error;
  }
  return false;
}

}  // namespace

DeviceMode ParseDeviceMode(const std::string &mode_str) {
  if (mode_str.empty() || mode_str == "cpu" || mode_str == "CPU") {
    return DeviceMode::kCpu;
  }
  if (mode_str == "auto" || mode_str == "AUTO") {
    return DeviceMode::kAuto;
  }
  if (mode_str == "gpu" || mode_str == "GPU" || mode_str == "cuda" ||
      mode_str == "CUDA") {
    return DeviceMode::kGpu;
  }
  throw std::logic_error("Invalid --device value: " + mode_str +
                         " (expected cpu, gpu, or auto)");
}

const char *DeviceModeName(DeviceMode mode) {
  switch (mode) {
    case DeviceMode::kCpu:
      return "cpu";
    case DeviceMode::kAuto:
      return "auto";
    case DeviceMode::kGpu:
      return "gpu";
  }
  return "cpu";
}

bool VerboseGpu() {
  const char *v = std::getenv("MEGAHIT_VERBOSE_GPU");
  return v != nullptr && v[0] != '\0' && v[0] != '0';
}

const CudaApi *AcquireCuda(DeviceMode mode, const char *stage_name) {
  if (mode == DeviceMode::kCpu) {
    return nullptr;
  }
  std::string err;
  if (TryLoadOnce(&err)) {
    const CudaApi &api = State().api;
    if (VerboseGpu()) {
      std::fprintf(stderr,
                   "[GPU] stage=%s active device=\"%s\" sm_%d%d lib=%s\n",
                   stage_name ? stage_name : "core", api.device_name.c_str(),
                   api.cc_major, api.cc_minor, api.lib_path.c_str());
    }
    return &api;
  }
  if (mode == DeviceMode::kGpu) {
    std::fprintf(stderr,
                 "[ERROR] --device gpu requested in stage=%s, but CUDA "
                 "initialization failed: %s\n",
                 stage_name ? stage_name : "core", err.c_str());
    std::exit(1);
  }
  std::fprintf(stderr, "[INFO] CUDA fallback to CPU (%s): %s\n",
               stage_name ? stage_name : "core", err.c_str());
  return nullptr;
}

bool ProbeCuda(std::string *out_info, std::string *out_err) {
  std::string err;
  if (TryLoadOnce(&err)) {
    const CudaApi &api = State().api;
    if (out_info) {
      *out_info = api.device_name + " (sm_" + std::to_string(api.cc_major) +
                  std::to_string(api.cc_minor) + ", " + api.lib_path + ")";
    }
    return true;
  }
  if (out_err) {
    *out_err = err;
  }
  return false;
}

void LogGpuStats(const char *stage, const MegahitGpuStats &st) {
  if (!VerboseGpu()) {
    return;
  }
  std::fprintf(stderr,
               "[GPU] %s: items=%llu upload=%.2fms kernel=%.2fms "
               "download=%.2fms peak_vram=%.2fMiB\n",
               stage, static_cast<unsigned long long>(st.items_processed),
               st.upload_ms, st.kernel_ms, st.download_ms,
               static_cast<double>(st.peak_vram_bytes) / (1024.0 * 1024.0));
}

}  // namespace megahit_cuda
