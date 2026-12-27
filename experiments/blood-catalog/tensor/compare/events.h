#pragma once
#include <cstdio>
#include <cstdlib>
#include <vector>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "QK replay requires Ampere or newer"
#endif

// Only in scratch builds. Start after the input copies, stop before D2H.
// Encoder mode preserves graph selection. Attention mode measures eager layers.
struct FbEvents;
static thread_local FbEvents *fb_call = nullptr;
struct FbEvents {
    std::vector<cudaEvent_t> stamps;
    int recorded = 0;
    void mark(int index) {
        if (index != recorded || size_t(index) >= stamps.size()) std::abort();
        ok(cudaEventRecord(stamps[index], stream));
        ++recorded;
    }
    cudaStream_t stream;
    cudaEvent_t a, b;
    static void ok(cudaError_t status) {
        if (status != cudaSuccess) std::abort();
    }
    explicit FbEvents(cudaStream_t s, int layers): stamps(2*layers), stream(s) {
        if (fb_call) std::abort();
        fb_call = this;
        for (auto &e : stamps) ok(cudaEventCreate(&e));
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
        if (size_t(recorded) != stamps.size()) std::abort();
        if (!stamps.empty()) {
            if (graph) std::abort();
            ms = 0;
            for (int i = 0; i < recorded; i += 2) {
                float t = 0;
                ok(cudaEventElapsedTime(&t, stamps[i], stamps[i+1]));
                ms += t;
            }
        }
        if (!mean && !tok) std::abort();
        int device = -1;
        cudaDeviceProp prop{};
        ok(cudaGetDevice(&device));
        ok(cudaGetDeviceProperties(&prop, device));
        const int sm = 10*prop.major + prop.minor;
        if (sm != FB_AB_SM) std::abort();
        char uuid[33];
        for (int i=0; i<16; ++i)
            std::snprintf(uuid+2*i, 3, "%02x", (unsigned char)prop.uuid.bytes[i]);
        const char *path = std::getenv("FB_AB_TRACE");
        if (!path) std::abort();
        FILE *fp = std::fopen(path, "ab");
        if (!fp) std::abort();
        // Keep the numerical payload separate from elapsed time and arm identity.
        size_t rows = (mean ? size_t(seqs) : 0) + (tok ? size_t(tokens) : 0);
        if (std::fprintf(fp, "%s %.9g %s %d %d %d %d %d %d %d %d %d %d %zu\n",
                arm, ms, uuid, sm, dtype, dim, seqs, tokens, tiles, width, int(graph),
                mean != nullptr, tok != nullptr, rows * width * sizeof(float)) < 0)
            std::abort();
        if (mean && std::fwrite(mean, sizeof(float), size_t(seqs)*width, fp) != size_t(seqs)*width)
            std::abort();
        if (tok && std::fwrite(tok, sizeof(float), size_t(tokens)*width, fp) != size_t(tokens)*width)
            std::abort();
        if (std::fclose(fp)) std::abort();
    }
    ~FbEvents() {
        fb_call = nullptr;
        for (auto e : stamps) ok(cudaEventDestroy(e));
        ok(cudaEventDestroy(a));
        ok(cudaEventDestroy(b));
    }
};
