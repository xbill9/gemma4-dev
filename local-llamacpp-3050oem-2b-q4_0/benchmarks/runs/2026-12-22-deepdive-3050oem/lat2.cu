// Per-operation driver cost, the operations llama.cpp does per token. Median of N, microseconds.
//   python-free: ./lat2   prints one JSON line
#include <cstdio>
#include <chrono>
#include <algorithm>
#include <vector>
#include <cuda_runtime.h>
__global__ void nop(int* p) { if (threadIdx.x == 0 && blockIdx.x == 0) p[0]++; }
template <class F> double med(int n, F f) {
  std::vector<double> v;
  for (int i = 0; i < n; i++) { auto t = std::chrono::steady_clock::now(); f();
    v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t).count()); }
  std::nth_element(v.begin(), v.begin() + n / 2, v.end()); return v[n / 2];
}
int main() {
  int* d; void* h; void* dbig; void* hbig;
  if (cudaMalloc(&d, 1 << 20) || cudaMalloc(&dbig, 3 << 20)) return 1;
  cudaMallocHost(&h, 1 << 20); cudaMallocHost(&hbig, 3 << 20);
  void* hpage = malloc(3 << 20);
  cudaStream_t s; cudaStreamCreate(&s);
  for (int i = 0; i < 2000; i++) nop<<<1, 1, 0, s>>>(d);
  cudaStreamSynchronize(s);
  // graphs of 82 and 1044 nodes: the drafter pass and the main-model pass
  auto mk = [&](int n) { cudaGraph_t g; cudaGraphExec_t e;
    cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal);
    for (int i = 0; i < n; i++) nop<<<1, 1, 0, s>>>(d);
    cudaStreamEndCapture(s, &g); cudaGraphInstantiate(&e, g, 0); return e; };
  cudaGraphExec_t g82 = mk(82), g1044 = mk(1044);
  for (int i = 0; i < 50; i++) { cudaGraphLaunch(g1044, s); cudaGraphLaunch(g82, s); }
  cudaStreamSynchronize(s);
  double lw = med(5000, [&] { nop<<<1, 1, 0, s>>>(d); cudaStreamSynchronize(s); });
  double bl = med(200, [&] { for (int i = 0; i < 100; i++) nop<<<1, 1, 0, s>>>(d); cudaStreamSynchronize(s); }) / 100;
  double gl82 = med(2000, [&] { cudaGraphLaunch(g82, s); });  // CPU cost of the launch call only
  cudaStreamSynchronize(s);
  double gl1044 = med(500, [&] { cudaGraphLaunch(g1044, s); cudaStreamSynchronize(s); });  // launch + run 1044 empty kernels
  double gcall1044 = med(500, [&] { cudaGraphLaunch(g1044, s); });  // launch call only
  cudaStreamSynchronize(s);
  double r4 = med(5000, [&] { cudaMemcpyAsync(h, d, 4, cudaMemcpyDeviceToHost, s); cudaStreamSynchronize(s); });
  double w4k = med(5000, [&] { cudaMemcpyAsync(d, h, 4096, cudaMemcpyHostToDevice, s); cudaStreamSynchronize(s); });
  double r1m = med(500, [&] { cudaMemcpyAsync(h, d, 1 << 20, cudaMemcpyDeviceToHost, s); cudaStreamSynchronize(s); });
  double r3m = med(500, [&] { cudaMemcpyAsync(hbig, dbig, 3 << 20, cudaMemcpyDeviceToHost, s); cudaStreamSynchronize(s); });
  double r3mp = med(300, [&] { cudaMemcpy(hpage, dbig, 3 << 20, cudaMemcpyDeviceToHost); });  // pageable host memory
  printf("{\"launch_wait_us\": %.2f, \"batched_launch_us\": %.2f, \"graph82_call_us\": %.2f, \"graph1044_call_us\": %.2f, "
         "\"graph1044_run_us\": %.1f, \"read_4B_us\": %.2f, \"write_4KB_us\": %.2f, \"read_1MB_us\": %.1f, "
         "\"read_3MB_pinned_us\": %.1f, \"read_3MB_pageable_us\": %.1f}\n",
         lw, bl, gl82, gcall1044, gl1044, r4, w4k, r1m, r3m, r3mp);
}
