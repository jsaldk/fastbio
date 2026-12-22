// One warp per pair. Consecutive lanes read consecutive alignment columns.
// The host replay target exercises the same pair decoding and per-lane logic.
#include <cstddef>
#include <cstdint>

#ifdef JET2_HOST_REPLAY
#define JET2_FN inline
#else
#include <cuda_runtime.h>
#define JET2_FN __device__ __forceinline__
#endif

namespace {
constexpr int kTable = 24 * 24;
struct Score {
    int32_t sum;
    int32_t aligned;
};

JET2_FN Score score_lane(const uint8_t* rows, int pair, int m, int width,
                         const int32_t* matrix, int lane) {
    // Match the exact CPU order (0,1), (0,2), ... (1,2), ...
    int i = 0;
    while (pair >= m - 1 - i) {
        pair -= m - 1 - i;
        ++i;
    }
    const int j = i + 1 + pair;
    const auto* a = rows + i * width;
    const auto* b = rows + j * width;
    Score s{};
    for (int c = lane; c < width; c += 32) {
        const int x = a[c], y = b[c];
        // GAP=23 and EXT=24 are both excluded, including terminal gaps.
        if (x < 23 && y < 23) {
            s.sum += matrix[24 * x + y];
            ++s.aligned;
        }
    }
    return s;
}

#ifndef JET2_HOST_REPLAY
constexpr int kWarps = 8;
__global__ void score_pairs(const uint8_t* rows, int count, int m, int width,
                            int npairs, const int32_t* matrix, int32_t* out) {
    __shared__ int32_t table[kTable];
    for (int i = threadIdx.x; i < kTable; i += blockDim.x)
        table[i] = matrix[i];
    __syncthreads();
    const int p = blockIdx.x * kWarps + threadIdx.x / 32;
    if (p >= count) return;  // Whole warp.
    const int task = p / npairs;
    const int lane = threadIdx.x % 32;
    Score s = score_lane(rows + size_t(task) * m * width, p % npairs, m,
                         width, table, lane);
    for (int delta = 16; delta; delta /= 2) {
        s.sum += __shfl_down_sync(0xffffffffu, s.sum, delta);
        s.aligned += __shfl_down_sync(0xffffffffu, s.aligned, delta);
    }
    if (!lane) {
        out[2 * p] = s.sum;
        out[2 * p + 1] = s.aligned;
    }
}
#endif
}  // namespace

// Distinct symbols keep the host test library out of production benchmarks.
#ifdef JET2_HOST_REPLAY
#define JET2_ENTRY jet2_host_replay
#else
#define JET2_ENTRY jet2_cuda_pairs_v1
#endif

extern "C" int JET2_ENTRY(const uint8_t* rows, int tasks, int m, int width,
                          const int32_t* matrix, int32_t* out) {
    if (!rows || !matrix || !out || tasks < 1 || tasks > (1 << 20) ||
        m < 2 || m > 51 || width < 1 || width > (1 << 20))
        return -1;
    const int npairs = m * (m - 1) / 2;
    const size_t total = size_t(tasks) * npairs;
    const size_t input_bytes = size_t(tasks) * m * width;
    const size_t output_bytes = total * 2 * sizeof(int32_t);
    if (input_bytes + output_bytes > (size_t(128) << 20)) return -1;
    // Ensure every possible partial sum fits a signed 32-bit accumulator.
    for (int k = 0; k < kTable; ++k)
        if (matrix[k] > INT32_MAX / width || matrix[k] < -INT32_MAX / width)
            return -1;

#ifdef JET2_HOST_REPLAY
    for (size_t p = 0; p < total; ++p) {
        Score warp[32];
        for (int lane = 0; lane < 32; ++lane)
            warp[lane] = score_lane(rows + (p / npairs) * m * width, p % npairs,
                                    m, width, matrix, lane);
        for (int d = 16; d; d /= 2) {
            for (int lane = 0; lane < d; ++lane) {
                warp[lane].sum += warp[lane + d].sum;
                warp[lane].aligned += warp[lane + d].aligned;
            }
        }
        out[2 * p] = warp[0].sum;
        out[2 * p + 1] = warp[0].aligned;
    }
    return 0;
#else
    // A single allocation and synchronous download delimit all device work.
    uint8_t* storage = nullptr;
    constexpr size_t table_bytes = kTable * sizeof(int32_t);
    cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&storage),
                                 table_bytes + output_bytes + input_bytes);
    if (err != cudaSuccess) return int(err);
    auto* lut = reinterpret_cast<int32_t*>(storage);
    auto* result = lut + kTable;
    auto* data = storage + table_bytes + output_bytes;
    err = cudaMemcpy(lut, matrix, table_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess)
        err = cudaMemcpy(data, rows, input_bytes, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        const int n = int(total);
        score_pairs<<<(n + kWarps - 1) / kWarps, 32 * kWarps>>>(
            data, n, m, width, npairs, lut, result);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess)
        err = cudaMemcpy(out, result, output_bytes, cudaMemcpyDeviceToHost);
    const cudaError_t freed = cudaFree(storage);
    return int(err == cudaSuccess ? freed : err);
#endif
}
