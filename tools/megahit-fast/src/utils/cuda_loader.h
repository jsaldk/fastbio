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

#ifndef MEGAHIT_UTILS_CUDA_LOADER_H
#define MEGAHIT_UTILS_CUDA_LOADER_H

#include <cstdint>
#include <string>

#include "cuda/megahit_cuda.h"

namespace megahit_cuda {

enum class DeviceMode {
  kCpu = 0,
  kAuto = 1,
  kGpu = 2,
};

DeviceMode ParseDeviceMode(const std::string &mode_str);
const char *DeviceModeName(DeviceMode mode);

struct CudaApi {
  bool loaded{false};
  std::string lib_path;
  std::string device_name;
  int cc_major{0};
  int cc_minor{0};

  int (*abi_version)(void){nullptr};
  int (*init)(char *, size_t, int *, int *, char *, size_t){nullptr};
  void (*shutdown)(void){nullptr};
  int (*set_map_index)(const MegahitSeedSlot *, uint64_t, int32_t, int32_t,
                       double, const uint32_t *, uint64_t, const uint64_t *,
                       const uint32_t *, uint32_t, MegahitGpuStats *, char *,
                       size_t){nullptr};
  int (*map_reads_batch)(const uint32_t *, uint64_t, uint64_t, uint32_t,
                         const uint64_t *, const uint32_t *, uint64_t,
                         MegahitGpuMapResult *, MegahitGpuStats *, char *,
                         size_t){nullptr};
  int (*radix_sort_u64_kv)(uint64_t *, uint64_t *, uint64_t, int, int,
                           MegahitGpuStats *, char *, size_t){nullptr};
  int (*iterate_filter)(const uint64_t *, uint64_t, uint32_t, uint32_t,
                        uint32_t, const uint32_t *, uint64_t, uint64_t,
                        uint32_t, const uint64_t *, const uint32_t *, uint64_t,
                        uint8_t *, MegahitGpuStats *, char *, size_t){nullptr};
  int (*set_reads)(const uint32_t *, uint64_t, uint64_t, uint32_t,
                   const uint64_t *, const uint32_t *, uint64_t,
                   MegahitGpuStats *, char *, size_t){nullptr};
  void (*clear_reads)(void){nullptr};
  int (*map_reads_resident)(MegahitGpuMapResult *, MegahitGpuStats *, char *,
                            size_t){nullptr};
  int (*iterate_filter_resident)(const uint64_t *, uint64_t, uint32_t, uint32_t,
                                 uint32_t, uint8_t *, MegahitGpuStats *, char *,
                                 size_t){nullptr};
  int (*count_kmers)(const uint32_t *, uint64_t, uint32_t, const uint64_t *,
                     const uint32_t *, uint64_t, uint32_t, uint32_t, uint64_t,
                     uint64_t, uint64_t, uint64_t *, uint16_t *, uint64_t *,
                     uint64_t *, uint32_t *, uint32_t *, MegahitGpuStats *,
                     char *, size_t){nullptr};
};

// Returns nullptr if CPU mode or (in auto mode) if CUDA unavailable.
// Calls xfatal / exit(1) if mode == kGpu and CUDA cannot be initialized.
// Never calls dlopen when mode == kCpu.
const CudaApi *AcquireCuda(DeviceMode mode, const char *stage_name);

// Probe CUDA availability without terminating (used by `checkgpu` subcommand).
bool ProbeCuda(std::string *out_info, std::string *out_err);

bool VerboseGpu();

void LogGpuStats(const char *stage, const MegahitGpuStats &st);

}  // namespace megahit_cuda

#endif  // MEGAHIT_UTILS_CUDA_LOADER_H
