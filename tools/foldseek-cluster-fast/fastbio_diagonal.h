// SPDX-License-Identifier: GPL-3.0-only
// Compute both diagonal scans together. Only the forward trace is consumed.
#pragma once
#include <algorithm>

template<class T>
static DistanceCalculator::LocalAlignment fastbio_diagonal(
        const T* q3, const T* qa, const T* t3, const T* ta,
        const T* r3, const T* ra, const T* u3, const T* ua,
        unsigned int length, short** mat3, short** matAA, int& reverseBest) {
    int score=0, best=0, start=0, end=0, next=0, reverse=0;
    reverseBest=0;
    for (unsigned int p=0; p<length; ++p) {
        score += mat3[int(q3[p])][int(t3[p])] + matAA[int(qa[p])][int(ta[p])];
        reverse += mat3[int(r3[p])][int(u3[p])] + matAA[int(ra[p])][int(ua[p])];
        reverse = std::max(0,reverse);
        reverseBest = std::max(reverseBest,reverse);
        if (score <= 0) {
            score=0;
            next=int(p)+1;
        }
        if (score > best) {
            best=score;
            end=int(p);
            start=next;
        }
    }
    return DistanceCalculator::LocalAlignment(start,end,best);
}
