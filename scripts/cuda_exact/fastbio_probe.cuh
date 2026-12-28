#pragma once

// Optional pre-capture calibration for the two dense, row-major encoder plans.
// Each engine and bucket owns its own descriptors, incumbent and winner.
#include <exact_tune.cuh>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <initializer_list>

namespace fb_probe {
inline bool flag(const char *key) {
    const char *value = std::getenv(key);
    return value && std::strcmp(value, "1") == 0;
}

// Both arms require the same native-device and execution-policy checks.
inline bool report_device(const cudaDeviceProp& prop, int device) {
    char pci[32]{}, uuid[33]{};
    int runtime = 0, driver = 0;
    if (!exact_tune::enabled() ||
        cudaDeviceGetPCIBusId(pci, sizeof(pci), device) != cudaSuccess ||
        cudaRuntimeGetVersion(&runtime) != cudaSuccess ||
        cudaDriverGetVersion(&driver) != cudaSuccess) return false;
    for (int i = 0; i < 16; ++i)
        std::snprintf(uuid + 2*i, 3, "%02x", unsigned((unsigned char)prop.uuid.bytes[i]));
    std::fprintf(stderr, "fastbio_lt sm=%d pci=%s uuid=%s runtime=%d driver=%d gpu=%s\n",
                 10 * prop.major + prop.minor, pci, uuid, runtime, driver, prop.name);
    return true;
}

// Log portable fields rather than opaque algorithm bytes or process pointers.
inline bool report_incumbent(const cublasLtMatmulAlgo_t& algo, int natural,
                             int m, int n, int k, bool fixed) {
    auto field = [&](auto attr, auto& value) {
        size_t written = 0;
        return cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &value,
            sizeof(value), &written) == CUBLAS_STATUS_SUCCESS && written == sizeof(value);
    };
    int id, tile, split, reduction;
    if (!field(CUBLASLT_ALGO_CONFIG_ID, id) || !field(CUBLASLT_ALGO_CONFIG_TILE_ID, tile) ||
        !field(CUBLASLT_ALGO_CONFIG_SPLITK_NUM, split) ||
        !field(CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, reduction)) return false;
#ifdef FASTBIO_MMA_EXPERIMENT
    unsigned int stages, swizzle, custom;
    unsigned short inner, cluster;
    if (!field(CUBLASLT_ALGO_CONFIG_STAGES_ID, stages) ||
        !field(CUBLASLT_ALGO_CONFIG_CTA_SWIZZLING, swizzle) ||
        !field(CUBLASLT_ALGO_CONFIG_CUSTOM_OPTION, custom) ||
        !field(CUBLASLT_ALGO_CONFIG_INNER_SHAPE_ID, inner) ||
        !field(CUBLASLT_ALGO_CONFIG_CLUSTER_SHAPE_ID, cluster)) return false;
    std::fprintf(stderr, "fastbio_mma stages=%u swizzle=%u custom=%u inner=%u cluster=%u\n",
                 stages, swizzle, custom, unsigned(inner), unsigned(cluster));
#endif
    std::fprintf(stderr, "fastbio_lt incumbent=%dx%dx%d index=%d id=%d tile=%d split=%d reduction=%d fixed=%d\n",
                 m, n, k, fixed ? 0 : natural, id, tile, split, reduction, int(fixed));
    std::fprintf(stderr, "fastbio_lt natural=%d\n", natural);
    return true;
}

struct Plan {
    bool pending = false;
    bool use_winner = false;
    size_t bytes = 0;
    char tag[96]{};
    cublasLtMatmulAlgo_t winner{};

    void arm(const char *name, int m, int n, int k, cudaDataType_t type, bool relu) {
        bytes = size_t(m) * n * (type == CUDA_R_32F ? 4 : 2);
        std::snprintf(tag, sizeof(tag), "%s_%dx%dx%d_type%d_relu%d",
                      name, m, n, k, int(type), int(relu));
        pending = true;
        use_winner = false;
    }

    template<class P>
    bool select(const P& p, cublasLtHandle_t handle, const void *B, const void *A,
                void *C, void *workspace, size_t capacity, cudaStream_t stream) {
        // The incumbent includes the encoder's existing 8-way search.
        // Lt sees transposed row-major buffers, so pass weights first.
        winner = p.algo;
        if (!p.has_algo || !exact_tune::select_lt(
                handle, p.desc, p.a_layout, p.b_layout, p.c_layout,
                B, A, C, bytes, workspace, capacity, stream, winner, tag)) return false;
        pending = false;
        use_winner = true;
        return true;
    }
};

#ifdef FASTBIO_MMA_EXPERIMENT
// Host-side accounting next to the actual WMMA launches. Keep the captured
// count separate from the eager reference, which runs before every replay.
struct Dispatch {
    int issued = 0;
    int captured = 0;

    bool report(bool graph, int layers, int width, int tokens, int bucket) const {
        const int launches = graph ? captured : issued;
        if (layers <= 0 || launches != layers) return false;
        std::fprintf(stderr,
                     "fastbio_mma launches=%d layers=%d width=%d tokens=%d bucket=%d graph=%d\n",
                     launches, layers, width, tokens, bucket, int(graph));
        return true;
    }
};
#endif

// Check the complete encoder against the immutable incumbent plans. Compare
// raw FP32 bytes before any token trimming, output conversion or file writing.
struct Audit {
    std::vector<unsigned char> expected;
    cudaEvent_t start = nullptr, stop = nullptr;
    ~Audit() {
        if (start) cudaEventDestroy(start);
        if (stop) cudaEventDestroy(stop);
    }
    bool begin(cudaStream_t stream) {
        return cudaEventCreate(&start) == cudaSuccess &&
               cudaEventCreate(&stop) == cudaSuccess &&
               cudaEventRecord(start, stream) == cudaSuccess;
    }

    static bool snapshot(cudaStream_t stream, std::vector<unsigned char>& dest,
                         const float *tokens, size_t nt, const float *pool, size_t np) {
        dest.resize((nt + np) * sizeof(float));
        if (cudaMemcpyAsync(dest.data(), tokens, nt * sizeof(float),
                            cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
        if (np && cudaMemcpyAsync(dest.data() + nt * sizeof(float), pool, np * sizeof(float),
                                  cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
            cudaStreamSynchronize(stream);
            return false;
        }
        return cudaStreamSynchronize(stream) == cudaSuccess;
    }

    template<class F>
    bool reference(std::initializer_list<Plan*> plans, bool tuned, F run, cudaStream_t stream,
                   float *tokens, size_t nt, float *pool = nullptr, size_t np = 0) {
        for (auto *p : plans) if (p->pending || p->use_winner != tuned) return false;
        for (auto *p : plans) p->use_winner = false;
        const auto status = run();
        for (auto *p : plans) p->use_winner = tuned;
        if (status != CUBLAS_STATUS_SUCCESS ||
            !snapshot(stream, expected, tokens, nt, pool, np)) return false;
        // A missing candidate write must not inherit the incumbent's result.
        return cudaMemsetAsync(tokens, 0xff, nt * sizeof(float), stream)
                       == cudaSuccess &&
               (!np || cudaMemsetAsync(pool, 0xff, np * sizeof(float), stream)
                       == cudaSuccess);
    }

    bool check(cudaStream_t stream, bool graph, bool tuned, const float *tokens, size_t nt,
               const float *pool = nullptr, size_t np = 0) const {
        std::vector<unsigned char> result;
        float ms = 0.0f;
        if (cudaEventRecord(stop, stream) != cudaSuccess ||
            cudaEventSynchronize(stop) != cudaSuccess ||
            cudaEventElapsedTime(&ms, start, stop) != cudaSuccess ||
            !std::isfinite(ms) || ms <= 0.0f) return false;
        if (!snapshot(stream, result, tokens, nt, pool, np) ||
            expected.empty() || result != expected) {
            std::fprintf(stderr, "fastbio_lt: encoder byte mismatch or read failure\n");
            return false;
        }
#ifdef FASTBIO_MMA_EXPERIMENT
        // Preserve the full pre-trimming token and pool bytes across processes.
        // File I/O is outside the CUDA event interval.
        const char *path = std::getenv("FASTBIO_MMA_RAW");
        std::FILE *out = path ? std::fopen(path, "ab") : nullptr;
        if (!out) return false;
        const size_t written = std::fwrite(result.data(), 1, result.size(), out);
        if (std::fclose(out) != 0 || written != result.size()) return false;
#endif
        std::fprintf(stderr, "fastbio_lt tuned=%d graph=%d checked=%zu ms=%.9g\n",
                     int(tuned), int(graph), result.size(), ms);
        return true;
    }
};
} // namespace fb_probe
