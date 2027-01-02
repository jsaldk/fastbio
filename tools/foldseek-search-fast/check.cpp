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

#include "fastbio_shared.h"
// Reference overlap loop from steineggerlab/foldseek da3e1228.
static void reference(const vector<vector<int>>& qPos, const vector<vector<int>>& standinMap,
                      const vector<size_t>& standinRegion, vector<size_t>& shared,
                      vector<size_t>& region, vector<size_t>& nearest) {
    const size_t n=qPos.size(), S=standinMap.size();
    for (size_t i = 0; i < n; i++) {
        size_t most = 0;
        for (size_t s = 0; s < S; s++) {
            size_t cnt = 0;
            for (int q : qPos[i]) {
                cnt += (standinMap[s][q] >= 0);
            }
            shared[i * S + s] = cnt;
            if (cnt > most) {
                most = cnt; region[i] = standinRegion[s]; nearest[i] = s;
            }
        }
    }

}
static void test(int len,size_t n,size_t count,bool bench) {
    vector<vector<int>> maps(count,vector<int>(len,-1)), pos(n);
    vector<size_t> groups(count);
    for (size_t j=0;j<count;++j) {
        groups[j]=j/2;
        for(int q=0;q<len;++q) if (gen()%3) maps[j][q]=q;
    }
    if(count>1) maps[1]=maps[0];
    for(size_t i=0;i<n;++i)
        for(int q=0;q<len;++q) if (i%10 && gen()%(i%5==1?100:4)==0) pos[i].push_back(q);
    vector<size_t> rows0(n*count), rows1(n*count), r0(n,SIZE_MAX),r1=r0,t0=r0,t1=r0;
    auto run=[&](bool fast){
        if(fast) fastbio_shared(pos,maps,groups,len,rows1,r1,t1);
        else reference(pos,maps,groups,rows0,r0,t0);
        return (fast ? rows1 : rows0).back();
    };
    run(false);run(true);
    require(rows0==rows1 && r0==r1 && t0==t1);
    if(bench) trial(run);
}
int main() {
    for(int len:{1,7,63,64,65,127,128,129,511,1543})
        for(int n:{3,31,32,151})
            for(int count:{1,3,4,9}) test(len,n,count,false);
    test(1024,4096,16,true);
}
