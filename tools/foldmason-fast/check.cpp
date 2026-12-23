// SPDX-License-Identifier: GPL-3.0-only
// Pilot comparisons with the upstream operation, compiled in isolation.
#include <cstdint>
#include <numeric>
#include <algorithm>
#include <vector>
#include <chrono>
#include <random>
#include <iostream>
#include <stdexcept>
using namespace std;
static mt19937 gen(261223);
static void require(bool ok) { if (!ok) throw runtime_error("different result"); }
static volatile uint64_t sink;
template<class Proc> static double elapsed(Proc p) {
    auto t=chrono::steady_clock::now();
    sink=p();
    return chrono::duration<double,milli>(chrono::steady_clock::now()-t).count();
}
template<class Proc> static void trial(Proc p) {
    vector<double> wall[2];
    p(false); p(true);
    for(int rep=0;rep<7;++rep)
        for(int j=0;j<2;++j) {
            int a=(rep+j)%2;
            wall[a].push_back(elapsed([&](){return p(a);}));
        }
    for (auto& w:wall) sort(w.begin(),w.end());
    cout << "baseline_ms=" << wall[0][3] << " candidate_ms=" << wall[1][3]
         << " ratio=" << wall[0][3]/wall[1][3] << endl;
}

// AlnSimple and UnionFind after steineggerlab/foldmason b4fa2990.
// The single-thread baseline uses std::sort for SORT_PARALLEL.
struct __attribute__((__packed__)) AlnSimple {
    unsigned int queryId, targetId;
    unsigned short score;
};
#define SORT_PARALLEL std::sort
class UnionFind {
    public:
        UnionFind(int n) {
            parent.resize(n);
            rank.resize(n, 0);
            std::iota(parent.begin(), parent.end(), 0);
        }

        int find(unsigned int x) {
            if (parent[x] != x) {
                parent[x] = find(parent[x]);
            }
            return parent[x];
        }

        void unionSets(unsigned int x, unsigned int y) {
            int rootX = find(x);
            int rootY = find(y);
            if (rootX != rootY) {
                if (rank[rootX] > rank[rootY]) {
                    parent[rootY] = rootX;
                } else if (rank[rootX] < rank[rootY]) {
                    parent[rootX] = rootY;
                } else {
                    parent[rootY] = rootX;
                    rank[rootX]++;
                }
            }
        }

    private:
        std::vector<unsigned int> parent, rank;
};

void sortHitsByScore(std::vector<AlnSimple> &hits) {
    SORT_PARALLEL(hits.begin(), hits.end(), [](const AlnSimple & a, const AlnSimple & b) {
        // sort by score then qId then tId
        if (a.score == b.score) {
            if (a.queryId == b.queryId) {
                return a.targetId < b.targetId;
            }
            return a.queryId < b.queryId;
        }
        return a.score > b.score;
    });
}

void mst(std::vector<AlnSimple>& hits, int n) {
    UnionFind uf(n);
    size_t mstEdges = 0;
    for (size_t i = 0; i < hits.size(); i++) {
        unsigned int root1 = uf.find(hits[i].queryId);
        unsigned int root2 = uf.find(hits[i].targetId);
        if (root1 != root2) {
            std::swap(hits[mstEdges], hits[i]);
            ++mstEdges;
            uf.unionSets(root1, root2);
        }
        if (mstEdges == static_cast<size_t>(n - 1)) {
            break;
        }
    }
    hits.resize(mstEdges);
}

#include "fastbio_mst.h"
static void compute(vector<AlnSimple>& v,int n,bool fast) {
    if (fast) fastbio_mst<AlnSimple,UnionFind>(v,n);
    else {sortHitsByScore(v); mst(v,n);}
}
int main() {
    for(int rep=0;rep<500;++rep) {
        unsigned n=1+gen()%120;
        vector<AlnSimple> v;
        for(unsigned i=0;i<n;++i) for(unsigned j=i+1;j<n;++j) {
            if (rep%3==0 && j>=n/2 && i<n/2) continue;
            if (rep%4==0 && gen()%3) continue;
            v.push_back({i,j,(unsigned short)(gen()%(1+rep%31))});
            if(gen()%23==0) v.push_back(v.back());
        }
        shuffle(v.begin(),v.end(),gen);
        auto a=v; compute(a,n,false); compute(v,n,true);
        require(a.size()==v.size());
        for(size_t i=0;i<a.size();++i)
            require(a[i].queryId==v[i].queryId && a[i].targetId==v[i].targetId && a[i].score==v[i].score);
    }
    const unsigned n=1024;
    vector<AlnSimple> full;
    for(unsigned i=0;i<n;++i) for(unsigned j=i+1;j<n;++j) full.push_back({i,j,(unsigned short)(gen()%5000)});
    trial([&](bool fast){auto v=full;compute(v,n,fast);return v.size()+v.back().score;});
}
