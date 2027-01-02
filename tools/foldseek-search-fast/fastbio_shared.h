// SPDX-License-Identifier: GPL-3.0-only
// Bitsets only for sufficiently dense, repeatedly reused stand-ins.
#pragma once
#include <algorithm>
#include <vector>
#include <cstddef>
#include <cstdint>

static void fastbio_shared(const std::vector<std::vector<int>>& qPos,
                           const std::vector<std::vector<int>>& maps,
                           const std::vector<size_t>& groups, size_t length,
                           std::vector<size_t>& shared, std::vector<size_t>& region,
                           std::vector<size_t>& nearest) {
    const size_t S = maps.size(), stride = (length + 63) / 64;
    const bool use = stride && S >= 4 && qPos.size() >= 32
                     && stride <= (1u<<20) / S;
    std::vector<uint64_t> bitmaps(use ? S*stride : 0), row(use ? stride : 0);
    if (use) {
        for (size_t j=0; j<S; ++j)
            for (size_t q=0; q<length; ++q)
                if (maps[j][q] >= 0)
                    bitmaps[j*stride+(q>>6)] |= uint64_t(1) << (q&63);
    }
    for (size_t i=0; i<qPos.size(); ++i) {
        size_t most = 0;
        // Match positions are strictly increasing by construction.
        const bool dense = use && qPos[i].size() >= 4*stride;
        if (dense) {
            std::fill(row.begin(),row.end(),0);
            for (int q : qPos[i]) row[q>>6] |= uint64_t(1) << (q&63);
        }
        for (size_t j=0; j<S; ++j) {
            size_t count = 0;
            if (dense) {
                for (size_t w=0; w<stride; ++w)
                    count += __builtin_popcountll(row[w] & bitmaps[j*stride+w]);
            } else {
                for (int q : qPos[i]) count += (maps[j][q] >= 0);
            }
            shared[i*S+j] = count;
            if (count > most) {
                most = count;
                region[i] = groups[j];
                nearest[i] = j;
            }
        }
    }
}
