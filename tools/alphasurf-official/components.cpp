// Face components under vertex sharing. Input and output buffers are caller-owned.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

using I = std::int32_t;

// Return component count, -1 for a sparse ID (use Python), -2 for failure.
extern "C" I alphasurf_components(const std::int64_t* faces, I n,
                                 I* labels, I* counts) noexcept {
    if (n == 0) return 0;
    if (n < 0 || !faces || !labels || !counts) return -2;
    try {
        const auto limit = std::size_t(n) * 3;
        std::vector<I> owner(limit + 1, -1);
        std::vector<I> parent(n, -1);  // negative size at roots
        auto find = [&](I x) {
            while (parent[x] >= 0) {
                if (parent[parent[x]] >= 0) parent[x] = parent[parent[x]];
                x = parent[x];
            }
            return x;
        };
        for (I i = 0; i < n; ++i) {
            I a = i;
            for (int j = 0; j < 3; ++j) {
                const auto v = faces[std::size_t(i) * 3 + j];
                if (v < 0 || std::uint64_t(v) > limit) return -1;
                if (owner[v] < 0) {
                    owner[v] = i;
                    continue;
                }
                I b = find(owner[v]);
                if (a == b) continue;
                if (parent[a] > parent[b]) std::swap(a, b);
                parent[a] += parent[b];
                parent[b] = a;
            }
        }
        // Reuse the owner buffer for root IDs. Assign IDs in input order.
        std::fill_n(owner.begin(), n, -1);
        I k = 0;
        for (I i = 0; i < n; ++i) {
            const I root = find(i);
            if (owner[root] < 0) {
                counts[k] = -parent[root];
                owner[root] = k++;
            }
            labels[i] = owner[root];
        }
        return k;
    } catch (...) {
        return -2;  // no exception may cross the C ABI
    }
}
