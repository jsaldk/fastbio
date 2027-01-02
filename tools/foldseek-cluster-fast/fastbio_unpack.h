// SPDX-License-Identifier: GPL-3.0-only
// Foldseek 2 target decoding. Leave query-only masking and scoring untouched.
#pragma once
#include <vector>
#include <cstddef>
struct FastBioTargetMap {
    char primary[256], auxiliary[256];
    bool ready = false;
    template<class A, class B>
    void prepare(const A& aa, const B& aux) {
        static_assert(Alphabet12St::STATE_CNT == 12 && Alphabet12St::PACKED_X == 252,
                      "unreviewed packed alphabet");
        ready=false;
        if (aa.alphabetSize < 21 || aux.alphabetSize < 12) return;
        for (size_t code=0; code<252; ++code) {
            primary[code] = aa.num2aa[code/12];
            auxiliary[code] = aux.num2aa[code%12];
        }
        primary[252] = 'X';
        auxiliary[252] = 'X';
        ready=true;
    }
    bool unpack(const char* src, size_t n, std::vector<char>& out, std::vector<char>& extra) const {
        if (!ready) return false;
        if (out.size()<n) out.resize(n);
        if (extra.size()<n) extra.resize(n);
        for (size_t i=0; i<n; ++i) {
            const unsigned char code = static_cast<unsigned char>(src[i]);
            if (code > 252) return false;
            out[i]=primary[code];
            extra[i]=auxiliary[code];
        }
        return true;
    }
};
