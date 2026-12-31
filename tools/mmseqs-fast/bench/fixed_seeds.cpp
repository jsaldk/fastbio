// Standalone correctness and timing probe. See fixed_seeds.md.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <iterator>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef WITH_WARPCC
#include "warpcc_jit.h"
#endif

using Clock = std::chrono::steady_clock;
using Seq = std::vector<uint8_t>;
using Words = std::vector<uint64_t>;
using Diag = std::array<int8_t, 21>;
using Kernel = size_t (*)(const uint8_t*, size_t, const int8_t*, int, uint64_t*, unsigned);
extern "C" size_t mmsf_fixed_seeds(const uint8_t*, size_t, const int8_t*, int, uint64_t*, unsigned);

struct Shape { unsigned id; std::string bits; int threshold; };
// Independent bit strings from prefilter/kmer.rs.
const Shape plans[] = {
    {5, "11111", 88}, {6, "111111", 112}, {7, "1111111", 122},
    {15, "110010000101", 88}, {16, "1101010011", 112}, {17, "11010110011", 122}
};
const Diag diag = {20,40,28,24,32,28,36,24,24,20,32,28,32,28,28,20,24,20,44,32,0};

Words reference(const Seq& s, const Shape& p, int threshold, const Diag& d) {
    Words expected;
    for (size_t i = 0; i + p.bits.size() <= s.size(); ++i) {
        uint64_t key = 0;
        int score = 0;
        bool valid = true;
        for (size_t j = p.bits.size(); j-- > 0;) {
            if (p.bits[j] == '0') continue;
            uint8_t c = s[i+j];
            if (c >= 20) { valid = false; break; }
            key = 20 * key + c;
            score += d[c];
        }
        if (valid && (threshold <= 0 || score >= threshold))
            expected.push_back((key << 16) | uint16_t(i));
    }
    return expected;
}

void check(Kernel f, const Seq& s, const Shape& p, int threshold, const Diag& d) {
    size_t cap = s.size() < p.bits.size() ? 0 : s.size() - p.bits.size() + 1;
    Words actual(cap + 2, UINT64_MAX);
    size_t count = f(s.data(), s.size(), d.data(), threshold, actual.data()+1, p.id);
    auto want = reference(s, p, threshold, d);
    if (actual.front() != UINT64_MAX || actual.back() != UINT64_MAX ||
        count != want.size() || !std::equal(want.begin(), want.end(), actual.begin()+1))
        throw std::runtime_error("packed output mismatch for " + p.bits);
}

int verify(Kernel f, const Shape& p, int threshold) {
    std::mt19937 rng(31);
    int checks = 0;
    for (unsigned n : {0, 4, 5, 6, 7, 9, 10, 11, 12, 13, 64, 513, 65549}) {
        for (unsigned alphabet : {1, 20, 21, 256}) {
            Seq s(n);
            for (auto& c : s) c = rng() % alphabet;
            Diag signed_diag;
            for (auto& v : signed_diag) v = int(rng() % 256) - 128;
            check(f, s, p, threshold, diag);
            check(f, s, p, threshold, signed_diag);
            checks += 2;
        }
    }
    return checks;
}

double ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now()-start).count();
}

// A runtime-offset C++ control, including the existing special case for k=6.
// This models extraction only. Measure the actual Rust binary separately.
template<unsigned K>
size_t offsets(const Seq& s, const std::vector<unsigned>& pat, int threshold, uint64_t* out) {
    size_t count = 0;
    for (size_t i = 0; i + pat.back() < s.size(); ++i) {
        uint32_t key = 0, power = 1;
        int score = 0;
        bool bad = false;
        for (size_t j = 0; j < (K ? K : pat.size()); ++j) {
            uint8_t c = s[i + pat[j]];
            bad |= c == 20;
            score += diag[c];
            key += power * c;
            power *= 20;
        }
        if (!bad && (threshold <= 0 || score >= threshold))
            out[count++] = (uint64_t(key) << 16) | uint16_t(i);
    }
    return count;
}

// Give the native compiler exactly the same constants as the JIT. These
// six thresholds are fixtures, not a dispatch policy for the command.
#define JIT_TRIAL 1
#include "../csrc/fixed_seeds.c"

template<unsigned Id, int Threshold>
size_t bound(const uint8_t* s, size_t n, const int8_t* d, int, uint64_t* out, unsigned) {
    return fixed(s, n, d, Threshold, out, Id);
}

Kernel bind(const Shape& p) {
    switch (p.id) {
    case 5: return bound<5, 88>;
    case 6: return bound<6, 112>;
    case 7: return bound<7, 122>;
    case 15: return bound<15, 88>;
    case 16: return bound<16, 112>;
    case 17: return bound<17, 122>;
    default: throw std::runtime_error("unknown shape");
    }
}

void bench(const std::vector<Seq>& batch, const Shape& p, Kernel jit) {
    std::vector<unsigned> pat;
    for (size_t j = 0; j < p.bits.size(); ++j)
        if (p.bits[j] == '1') pat.push_back(j);
    Words out(1024);
    int modes = jit ? 4 : 3;
    Kernel arms[] = {nullptr, mmsf_fixed_seeds, bind(p), jit};
    auto run = [&](int mode, const Seq& s) {
        if (mode == 0) return (pat.size() == 6 ? offsets<6> : offsets<0>)(s, pat, p.threshold, out.data());
        Kernel f = arms[mode];
        return f(s.data(), s.size(), diag.data(), p.threshold, out.data(), p.id);
    };
    for (const auto& s : batch) {
        auto expected = reference(s, p, p.threshold, diag);
        for (int i = 0; i < modes; ++i) {
            std::fill(out.begin(), out.end(), UINT64_MAX);
            if (run(i, s) != expected.size() || !std::equal(expected.begin(), expected.end(), out.begin()))
                throw std::runtime_error("batch mismatch");
        }
    }
    std::array<std::vector<double>, 4> samples;
    uint64_t total = 0;
    for (int round = 0; round < 2*modes; ++round) {
        for (int j = 0; j < modes; ++j) {
            // All rotations of forward and reverse order.
            int i = (round/2 + (round%2 ? modes-1-j : j)) % modes;
            auto start = Clock::now();
            uint64_t sum = 0;
            for (const auto& s : batch) {
                size_t n = run(i, s);
                if (n) sum += out[n-1] + n;
            }
            samples[i].push_back(ms(start));
            if ((round || j) && total != sum) throw std::runtime_error("timed pass diverged");
            total = sum;
        }
    }
    const char* names[] = {"offsets_cpp", "fixed_c", "bound_cpp", "warpcc"};
    for (int i = 0; i < modes; ++i) {
        auto& t = samples[i];
        std::sort(t.begin(), t.end());
        std::printf(" %s_ms=%.3f", names[i], (t[modes-1]+t[modes])/2);
    }
    std::puts("");
}

#ifdef WITH_WARPCC
using Context = std::unique_ptr<WarpccJitCtx, decltype(&warpcc_jit_destroy)>;
using Module = std::unique_ptr<WarpccJitMod, decltype(&warpcc_jit_unload)>;
[[noreturn]] void fail(char* error) {
    std::string message = error ? error : "libwarpcc failed";
    warpcc_jit_free(error);
    throw std::runtime_error(message);
}

Module compile(WarpccJitCtx* ctx, const std::string& code, const Shape& p) {
    // Bind only benchmark constants. No input data becomes source text.
    std::string src = "#define JIT_TRIAL 1\n" + code +
        "\nextern \"C\" size_t trial(const uint8_t* s, size_t n, const int8_t* d,"
        "int, uint64_t* out, unsigned) { return fixed(s,n,d," +
        std::to_string(p.threshold) + ",out," + std::to_string(p.id) + "); }\n";
    char* error = nullptr;
    auto start = Clock::now();
    Module mod(warpcc_jit_compile_and_load(ctx, src.data(), src.size(), nullptr, 0, &error),
               warpcc_jit_unload);
    if (!mod) fail(error);
    std::printf(" compile_load_ms=%.3f", ms(start));
    return mod;
}
#endif

int main(int argc, char** argv) try {
    std::mt19937 rng(379);
    std::vector<Seq> batch(4096);
    for (auto& s : batch) {
        s.resize(64 + rng()%961);
        for (auto& c : s) c = rng()%20;
        if (rng()%2) {
            size_t start = rng() % (s.size()-16);
            std::fill_n(s.begin()+start, 16, 20);
        }
    }
#ifdef WITH_WARPCC
    if (argc != 2 || argv[1][0] != '/') throw std::runtime_error("expected absolute warpcc path");
    std::ifstream input("csrc/fixed_seeds.c");
    if (!input) throw std::runtime_error("run from a trusted mmseqs-fast checkout");
    std::string code((std::istreambuf_iterator<char>(input)), {});
    WarpccJitOpts opts;
    warpcc_jit_opts_init(&opts);
    opts.warpcc_bin = argv[1];
    opts.max_workers = 1;
    opts.enable_plugins = opts.allow_default_dlsym = opts.allow_host_includes = 0;
    opts.march_native = 0;
    char* error = nullptr;
    auto start = Clock::now();
    Context ctx(warpcc_jit_create(&opts, &error), warpcc_jit_destroy);
    if (!ctx) fail(error);
    std::printf("create_ms=%.3f\n", ms(start));
#else
    (void)argv;
    if (argc != 1) throw std::runtime_error("rebuild with WITH_WARPCC for JIT");
#endif
    size_t residues = 0;
    for (const auto& s : batch) residues += s.size();
    std::printf("records=%zu residues=%zu\n", batch.size(), residues);
    for (const auto& p : plans) {
        int cases = 0;
        for (int thr : {-1, 0, 1, p.threshold, 154, INT32_MAX})
            cases += verify(mmsf_fixed_seeds, p, thr);
        std::printf("shape=%s threshold=%d aot_checks=%d", p.bits.c_str(), p.threshold, cases);
        std::printf(" bound_checks=%d", verify(bind(p), p, p.threshold));
        Kernel jit = nullptr;
#ifdef WITH_WARPCC
        auto mod = compile(ctx.get(), code, p);
        jit = reinterpret_cast<Kernel>(warpcc_jit_sym(mod.get(), "trial"));
        if (!jit) throw std::runtime_error("missing kernel");
        std::printf(" jit_checks=%d", verify(jit, p, p.threshold));
#endif
        bench(batch, p, jit);
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
