#pragma once
#include <cstdio>
#include <cstdlib>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "QK replay requires Ampere or newer"
#endif

// Only in scratch builds. Start after the input copies, stop before D2H.
// Preserve the current graph/direct launch decision in every arm.
struct FbEvents {
    cudaStream_t stream;
    cudaEvent_t a, b;
    static void ok(cudaError_t status) {
        if (status != cudaSuccess) std::abort();
    }
    explicit FbEvents(cudaStream_t s): stream(s) {
        ok(cudaEventCreate(&a));
        ok(cudaEventCreate(&b));
        ok(cudaEventRecord(a, stream));
    }
    void stop() { ok(cudaEventRecord(b, stream)); }
    void save(const char *arm, int dtype, int dim, int seqs, int tokens, int tiles,
              int width, bool graph, const float *mean, const float *tok) {
        float ms = 0;
        ok(cudaEventSynchronize(b));
        ok(cudaEventElapsedTime(&ms, a, b));
        if (!mean && !tok) std::abort();
        const char *path = std::getenv("FB_AB_TRACE");
        if (!path) std::abort();
        FILE *fp = std::fopen(path, "ab");
        if (!fp) std::abort();
        // Keep the numerical payload separate from elapsed time and arm identity.
        size_t rows = (mean ? size_t(seqs) : 0) + (tok ? size_t(tokens) : 0);
        if (std::fprintf(fp, "%s %.9g %d %d %d %d %d %d %d %d %d %zu\n",
                arm, ms, dtype, dim, seqs, tokens, tiles, width, int(graph),
                mean != nullptr, tok != nullptr, rows * width * sizeof(float)) < 0)
            std::abort();
        if (mean && std::fwrite(mean, sizeof(float), size_t(seqs)*width, fp) != size_t(seqs)*width)
            std::abort();
        if (tok && std::fwrite(tok, sizeof(float), size_t(tokens)*width, fp) != size_t(tokens)*width)
            std::abort();
        if (std::fclose(fp)) std::abort();
    }
    ~FbEvents() {
        ok(cudaEventDestroy(a));
        ok(cudaEventDestroy(b));
    }
};
