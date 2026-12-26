// Driver overhead per operation: small kernel launch+wait, launch only, small copies.
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
__global__ void nop(int*p){ if(threadIdx.x==0&&blockIdx.x==0) p[0]++; }
template<class F> double med(int n,F f){ std::vector<double> v; for(int i=0;i<n;i++){ auto t=std::chrono::steady_clock::now(); f(); v.push_back(std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()); } std::nth_element(v.begin(),v.begin()+n/2,v.end()); return v[n/2]; }
int main(){ int*d; if(cudaMalloc(&d,1<<20)) return 1; void*h; cudaMallocHost(&h,1<<20); for(int i=0;i<2000;i++) nop<<<1,1>>>(d); cudaDeviceSynchronize();
 double a=med(5000,[&]{nop<<<1,1>>>(d);cudaDeviceSynchronize();}); double b=med(200,[&]{for(int i=0;i<100;i++)nop<<<1,1>>>(d);cudaDeviceSynchronize();})/100;
 double c=med(5000,[&]{cudaMemcpy(h,d,4,cudaMemcpyDeviceToHost);}); double e=med(5000,[&]{cudaMemcpy(d,h,4096,cudaMemcpyHostToDevice);}); double g=med(500,[&]{cudaMemcpy(h,d,1<<20,cudaMemcpyDeviceToHost);});
 printf("launch+wait %.2f us, batched launch %.2f us, read 4B %.2f us, write 4KB %.2f us, read 1MB %.1f us\n",a,b,c,e,g); }
