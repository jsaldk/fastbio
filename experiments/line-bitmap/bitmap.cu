#include <cuda_runtime.h>
#include <stdint.h>

// Block size must be a multiple of 32. One warp produces four bytes.
__global__ void lf_bitmap_device(const uint8_t *src, size_t n, uint8_t *dst) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned lane = threadIdx.x & 31;
    unsigned bits = __ballot_sync(0xffffffffu, i < n && src[i] == 10);
    if (lane < 4) {
        size_t start = (i - lane) + 8 * lane;
        if (start < n) dst[start / 8] = (uint8_t)(bits >> (8 * lane));
    }
}

// Staging bridge for the parity checker only. Production callers with
// device-resident input can launch the kernel directly on their stream.
#ifdef LF_BITMAP_CHECK
extern "C" int lf_bitmap(const uint8_t *src, size_t n, uint8_t *dst) {
    if (!n) return 0;
    if (n > 65536) return (int)cudaErrorInvalidValue;
    const size_t bytes = (n + 7) / 8;
    uint8_t *buffer = nullptr;
    cudaError_t err = cudaMalloc(&buffer, n + bytes);
    if (err != cudaSuccess) return (int)err;
    err = cudaMemcpy(buffer, src, n, cudaMemcpyHostToDevice);
    if (err == cudaSuccess) {
        lf_bitmap_device<<<(n + 255) / 256, 256>>>(buffer, n, buffer + n);
        err = cudaGetLastError();
    }
    if (err == cudaSuccess)
        err = cudaMemcpy(dst, buffer + n, bytes, cudaMemcpyDeviceToHost);
    cudaError_t cleanup = cudaFree(buffer);
    return (int)(err == cudaSuccess ? cleanup : err);
}
#endif
