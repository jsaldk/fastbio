// SPDX-License-Identifier: GPL-3.0-only
// FoldMason pilot. Keep the upstream edge order and its UnionFind implementation.
#pragma once
#include <algorithm>
#include <vector>
#include <cstddef>

template<class Edge, class Components>
static void fastbio_mst(std::vector<Edge>& edges, int n) {
    if (n <= 1) { edges.clear(); return; }
    const auto before = [](const Edge& a, const Edge& b) {
        if (a.score != b.score) return a.score > b.score;
        if (a.queryId != b.queryId) return a.queryId < b.queryId;
        return a.targetId < b.targetId;
    };
    Components forest(n);
    const size_t goal = static_cast<size_t>(n - 1);
    size_t accepted = 0, first = 0;
    size_t width = static_cast<size_t>(n) * 4;
    while (first < edges.size() && accepted < goal) {
        const size_t last = first + std::min(width, edges.size() - first);
        if (last < edges.size())
            std::nth_element(edges.begin()+first, edges.begin()+last, edges.end(), before);
        std::sort(edges.begin()+first, edges.begin()+last, before);
        // accepted <= i. Every swap stays within the processed prefix.
        for (size_t i = first; i < last && accepted < goal; ++i) {
            unsigned int a = forest.find(edges[i].queryId);
            unsigned int b = forest.find(edges[i].targetId);
            if (a == b) continue;
            std::swap(edges[accepted++], edges[i]);
            forest.unionSets(a,b);
        }
        first = last;
        width = std::min(edges.size(), width * 2);
    }
    edges.resize(accepted);
}
