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

// Reference kernel from steineggerlab/foldseek da3e1228.
struct DistanceCalculator {
    struct LocalAlignment {
        int startPos, endPos;
        unsigned int score;
        LocalAlignment(int a, int b, int c):startPos(a),endPos(b),score(c){}
    };
};
#include "fastbio_diagonal.h"
template<typename T>
static DistanceCalculator::LocalAlignment ungappedAlignment(const T *seq3Di1,
                                                            const T *seqAA1,
                                                            const T *seq3Di2,
                                                            const T *seqAA2,
                                                            const unsigned int length,
                                                            short **sub3DiMat,
                                                            short **subAAMat) {
    int maxScore = 0;
    int maxEndPos = 0;
    int maxStartPos = 0;
    int minPos = -1;
//        int maxMinPos = 0;
    int score = 0;
    for(unsigned int pos = 0; pos < length; pos++){
        int curr3Di = sub3DiMat[static_cast<int>(seq3Di1[pos])][static_cast<int>(seq3Di2[pos])];
        int currAAi = subAAMat[static_cast<int>(seqAA1[pos])][static_cast<int>(seqAA2[pos])];
        score = curr3Di + currAAi + score;
        const bool isMinScore = (score <= 0);
        score =  (isMinScore) ? 0 : score;
        minPos = (isMinScore) ? pos : minPos;
        const bool isNewMaxScore = (score > maxScore);
        maxEndPos = (isNewMaxScore) ? pos : maxEndPos;
        maxStartPos = (isNewMaxScore) ? minPos + 1 : maxStartPos;
        maxScore = (isNewMaxScore)? score : maxScore;
    }
    return DistanceCalculator::LocalAlignment(maxStartPos, maxEndPos, maxScore);
}

int main() {
    short a[21][21], b[21][21], *x[21], *y[21];
    for(int i=0;i<21;++i) {
        x[i]=a[i];y[i]=b[i];
        for(int j=0;j<21;++j) {a[i][j]=gen()%11-6; b[i][j]=gen()%7-3;}
    }
    const size_t count=8192, L=512;
    vector<unsigned char> seq(6*count*L);
    for(auto& c:seq) c=gen()%21;
    auto run=[&](bool fast,bool check) {
        uint64_t total=0;
        for(size_t i=0;i<count;++i) {
            auto* p=seq.data()+i*L*6;
            unsigned n=check?i%(L+1):L;
            auto* u=(i%2?p+L:p+5*L);
            auto* v=(i%2?p+5*L:p+2*L);
            int reverse=0;
            if(fast || check) {
                auto hit=fastbio_diagonal(p,p+L,p+2*L,p+3*L,p+4*L,u,v,p+3*L,n,x,y,reverse);
                total += hit.startPos+hit.endPos+hit.score+reverse;
                if(check) {
                    auto f=ungappedAlignment(p,p+L,p+2*L,p+3*L,n,x,y);
                    auto r=ungappedAlignment(p+4*L,u,v,p+3*L,n,x,y);
                    require(hit.startPos==f.startPos && hit.endPos==f.endPos && hit.score==f.score && unsigned(reverse)==r.score);
                }
            } else {
                auto f=ungappedAlignment(p,p+L,p+2*L,p+3*L,n,x,y);
                auto r=ungappedAlignment(p+4*L,u,v,p+3*L,n,x,y);
                total += f.startPos+f.endPos+f.score+r.score;
            }
        }
        return total;
    };
    run(true,true);
    require(run(true,false)==run(false,false));
    trial([&](bool fast){return run(fast,false);});
}
