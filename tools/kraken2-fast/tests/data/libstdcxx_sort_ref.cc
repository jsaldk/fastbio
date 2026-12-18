#include <algorithm>
#include <vector>
#include <cstdio>
#include <cstdint>
// Emits libstdc++ std::sort tie order for random (count,id) inputs.
int main(){ uint64_t x=88172645463325252ULL;
 for(int n: {0,1,2,3,6,15,16,17,33,100,1000,5000}){ for(int m: {2,7,1000}){
  std::vector<std::pair<uint64_t,int>> v; for(int i=0;i<n;i++){x^=x<<13;x^=x>>7;x^=x<<17; v.push_back({x%m,i});}
  std::sort(v.begin(),v.end(),[](const std::pair<uint64_t,int>&a,const std::pair<uint64_t,int>&b){return a.first>b.first;});
  printf("%d %d",n,m); for(auto&e:v) printf(" %llu:%d",(unsigned long long)e.first,e.second); printf("\n");}}
 std::vector<std::pair<uint32_t,uint32_t>> w={{0,0},{2,1},{0,2},{2,3},{1,4},{0,5}};
 std::sort(w.begin(),w.end(),[](auto&a,auto&b){return a.first>b.first;}); for(auto&e:w) printf("(%u,%u)",e.first,e.second); printf("\n");}
