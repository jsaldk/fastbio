// SPDX-License-Identifier: GPL-3.0-only
// Extracted target split and bidirectional Util::canBeCovered after Foldseek da3e1228.
#include <cstdint>
#include <array>
#include <vector>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>
using namespace std;
struct Alphabet12St { static const size_t STATE_CNT=12; static const unsigned char PACKED_X=252; };
struct Alphabet {int alphabetSize; const char *num2aa;};
#include "fastbio_unpack.h"
static const Alphabet aa{21,"ARNDCQEGHILKMFPSTWYVX"}, aux{12,"ABCDEFGHIJKL"};

static void reference(const char* src,size_t len,vector<char>& primary,vector<char>& auxiliary) {
    if(primary.size()<len) primary.resize(len);
    if(auxiliary.size()<len) auxiliary.resize(len);
    for(size_t i=0;i<len;++i) {
        unsigned char code = static_cast<unsigned char>(src[i]);
        if(code==Alphabet12St::PACKED_X) {
            primary[i]='X'; auxiliary[i]='X'; continue;
        }
        primary[i]=aa.num2aa[code/Alphabet12St::STATE_CNT];
        auxiliary[i]=aux.num2aa[code%Alphabet12St::STATE_CNT];
    }
}
static bool allowed(float q,float t,float thr) { return q/t>=thr && t/q>=thr; }
static volatile uint64_t sink;
static void check(bool ok) {if(!ok) throw runtime_error("comparison failed");}

int main() {
    mt19937 gen(261223);
    FastBioTargetMap lut;
    lut.prepare(aa,aux);
    vector<char> src, a,b,c,d;
    for(int i=0;i<=252;++i) src.push_back(char(i));
    for(int i=0;i<1001;++i) {
        if(i) {
            src.resize(gen()%1025);
            for(char& x:src) x=char(gen()%253);
        }
        reference(src.data(),src.size(),a,b);
        check(lut.unpack(src.data(),src.size(),c,d));
        check(a==c && b==d);
    }
    for(int code=253;code<=255;++code) {
        char bad=char(code);
        check(!lut.unpack(&bad,1,c,d));
    }
    lut.prepare(Alphabet{20,aa.num2aa},aux);
    check(!lut.ready && !lut.unpack(src.data(),src.size(),c,d));
    lut.prepare(aa,Alphabet{11,aux.num2aa});
    check(!lut.ready);
    const size_t count=16384;
    vector<vector<char>> targets(count);
    for(auto& row:targets) {
        row.resize(128+gen()%769);
        for(char& x:row) x=char(gen()%253);
    }
    for(float thr:{0.f,0.5f,0.8f,0.9f}) {
        size_t accepted=0, residues=0, kept=0;
        for(auto& row:targets) {
            residues+=row.size();
            if(allowed(512,row.size(),thr)) {++accepted;kept+=row.size();}
        }
        auto run=[&](int arm,bool verify) {
            uint64_t acc=0;
            FastBioTargetMap tmp;
            if(arm&1) tmp.prepare(aa,aux);
            vector<char> p,q;
            for(size_t j=0;j<targets.size();++j) {
                auto& row=targets[j];
                if((arm&2) && !allowed(512,row.size(),thr)) continue;
                if(arm&1) check(tmp.unpack(row.data(),row.size(),p,q));
                else reference(row.data(),row.size(),p,q);
                // Keep both stores observable even if the late predicate rejects.
                asm volatile("" : : "r"(p.data()), "r"(q.data()) : "memory");
                if(!(arm&2) && !allowed(512,row.size(),thr)) continue;
                if(verify) {
                    reference(row.data(),row.size(),a,b);
                    check(equal(p.begin(),p.begin()+row.size(),a.begin()));
                    check(equal(q.begin(),q.begin()+row.size(),b.begin()));
                }
                acc=acc*31+p[0]+q[row.size()-1]+j;
            }
            return acc;
        };
        auto expected=run(0,true);
        for(int arm=1;arm<4;++arm) check(run(arm,true)==expected);
        vector<double> samples[4];
        for(int i=0;i<8;++i) {
            for(int j=0;j<4;++j) {
                int arm=(i+j)%4;
                auto start=chrono::steady_clock::now();
                sink=run(arm,false);
                samples[arm].push_back(chrono::duration<double,milli>(chrono::steady_clock::now()-start).count());
            }
        }
        cout<<"threshold="<<thr<<" kept="<<accepted<<"/"<<count<<" residues="<<kept<<"/"<<residues;
        for(auto& s:samples) {
            sort(s.begin(),s.end());
            cout<<" "<<(s[3]+s[4])*0.5;
        }
        cout<<endl;
    }
}
