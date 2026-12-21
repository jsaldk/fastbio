// CPU oracle, host test of the actual CUDA vote, and optional native timing.
// See SH_CUDA.md. Deliberately use the original row-major CPU indexing here.
#include "../cuda/ft_sh.cuh"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <random>
#include <vector>
#include <omp.h>
using std::vector;
using Clock = std::chrono::steady_clock;
#ifdef FT_SH_NATIVE
extern "C" int ftc_init(int, char *, int);
extern "C" int ftc_sh_begin(const int *, int, int, int);
extern "C" int ftc_sh_run(const double *, int, int *);
extern "C" int ftc_sh_end();
extern "C" const char *ftc_last_error();
static void check(int rc) {
    if (rc) { std::fprintf(stderr, "%s\n", ftc_last_error()); std::exit(2); }
}
#endif

static int oracle(int np, const int *row, const double *ll, const double *sites) {
    double sum[] = {-ll[0], -ll[1], -ll[2]};
    for (int j = 0; j < np; ++j)
        for (int t = 0; t < 3; ++t)
            sum[t] += sites[t * np + row[j]];
    int best = 0;
    for (int t = 1; t < 3; ++t) if (sum[t] > sum[best]) best = t;
    double x = sum[best] - sum[(best + 1) % 3];
    double y = sum[best] - sum[(best + 2) % 3];
    double a = ll[0] - ll[1], b = ll[0] - ll[2];
    return (x < y ? x : y) < (a < b ? a : b);
}

static void trial(int np, int nb, int n, int repeats, bool edges = false) {
    std::mt19937 rng(np + 37 * nb + 101 * n);
    vector<int> columns(np * nb);
    for (int &c : columns) c = rng() % np;
    const int stride = 3 + np * 3;
    vector<double> data(n * stride);
    for (int k = 0; k < n; ++k) {
        double *p = data.data() + k * stride;
        for (int t = 0; t < 3; ++t) {
            for (int j = 0; j < np; ++j) {
                double x = (1 + rng() % 10000) / 10001.0;
                if (edges && k == 0) x = 0.5;
                if (edges && k == 1 && j == t) x = 0;
                if (edges && k == 2 && j == t) x = 1e-300;
                if (edges && k == 3 && j == t) x = std::nextafter(0.5, 1.0);
                p[3 + t * np + j] = x;
                p[t] += std::log(x);
            }
        }
        // Exercise both large and marginal support, including exact ties.
        for (int t = 1; t < 3; ++t) {
            if (p[t] > p[0]) {
                std::swap(p[0], p[t]);
                std::swap_ranges(p + 3, p + 3 + np, p + 3 + t * np);
            }
        }
    }
    vector<int> cpu(n), actual(n), transposed(columns.size());
    vector<double> pack(data.size());
    auto prepare = [&] {
        for (int r = 0; r < nb; ++r)
            for (int j = 0; j < np; ++j)
                transposed[j * nb + r] = columns[r * np + j];
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < n; ++k) {
            const double *p = data.data() + k * stride;
            double *q = pack.data() + k * stride;
            std::copy_n(p, 3, q);
            for (int j = 3; j < stride; ++j) q[j] = std::log(p[j]);
        }
    };
    prepare();
    int errors = 0;
    #pragma omp parallel for reduction(+:errors) schedule(static)
    for (int k = 0; k < n; ++k) {
        const double *p = pack.data() + k * stride;
        for (int r = 0; r < nb; ++r) {
            const int want = oracle(np, columns.data() + r * np, p, p + 3);
            errors += want != ft_sh_vote(np, nb, transposed.data() + r, p, p + 3);
        }
    }
    if (errors) { std::fprintf(stderr, "%d host vote mismatches\n", errors); std::exit(3); }
    auto baseline = [&] {
        #pragma omp parallel for schedule(static)
        for (int k = 0; k < n; ++k) {
            const double *p = data.data() + k * stride;
            vector<double> logs(3 * np);
            for (int j = 0; j < 3 * np; ++j) logs[j] = std::log(p[3 + j]);
            int count = 0;
            for (int r = 0; r < nb; ++r)
                count += oracle(np, columns.data() + r * np, p, logs.data());
            cpu[k] = count;
        }
    };
    baseline();
#ifdef FT_SH_NATIVE
    auto gpu = [&] {
        prepare();
        check(ftc_sh_begin(transposed.data(), np, nb, n));
        check(ftc_sh_run(pack.data(), n, actual.data()));
        check(ftc_sh_end());
    };
    // Two batches through the same workspace, second one shorter.
    check(ftc_sh_begin(transposed.data(), np, nb, n));
    check(ftc_sh_run(pack.data(), n, actual.data()));
    if (cpu != actual) std::exit(4);
    // Poison the whole destination. A stale result, a no-op, or writing the
    // previous batch size must fail even when the expected count is zero.
    std::fill(actual.begin(), actual.end(), -1);
    check(ftc_sh_run(pack.data() + (n - 1) * stride, 1, actual.data()));
    if (actual.front() != cpu.back() ||
        !std::all_of(actual.begin() + 1, actual.end(), [](int c) { return c == -1; }))
        std::exit(5);
    check(ftc_sh_end());
#endif
    vector<double> times, device_times;
    auto time_ms = [](auto &call) {
        auto start = Clock::now();
        call();
        return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
    };
    for (int i = 0; i < repeats; ++i) {
#ifdef FT_SH_NATIVE
        if (i % 2) device_times.push_back(time_ms(gpu));
#endif
        times.push_back(time_ms(baseline));
#ifdef FT_SH_NATIVE
        if (!(i % 2)) device_times.push_back(time_ms(gpu));
        if (cpu != actual) std::exit(6);
#endif
    }
    std::sort(times.begin(), times.end());
    const double cpu_ms = times[repeats / 2];
    std::printf("PASS sites=%d boot=%d nodes=%d votes=%d accepted=%d cpu_ms=%.3f",
                np, nb, n, nb * n, std::accumulate(cpu.begin(), cpu.end(), 0), cpu_ms);
#ifdef FT_SH_NATIVE
    std::sort(device_times.begin(), device_times.end());
    double gpu_ms = device_times[repeats / 2];
    std::printf(" cuda_ms=%.3f speedup=%.3fx", gpu_ms, cpu_ms / gpu_ms);
#endif
    std::puts("");
}

int main() {
    std::printf("OpenMP threads=%d\n", omp_get_max_threads());
#ifdef FT_SH_NATIVE
    char device[256] = {};
    check(ftc_init(0, device, sizeof device));
    std::printf("CUDA device=%s\n", device);
#else
    std::puts("Host tests only, no CUDA timings");
#endif
    trial(1, 1, 1, 1);
    trial(7, 129, 9, 1, true);
    trial(63, 31, 5, 1);
    trial(1024, 128, 13, 1);
    trial(1025, 257, 33, 1);
    trial(860, 1000, 64, 9);
    trial(128, 8192, 64, 9);
}
