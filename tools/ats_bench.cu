// ats_bench.cu - the two host-memory paths that POWER9 ATS is supposed to speed up.
//
//   (1) pinned, mapped host memory read by a kernel (cudaHostAlloc + cudaHostGetDevicePointer)
//   (2) UVM managed memory whose pages are resident on the host (cudaMallocManaged + CPU touch /
//       cudaMemPrefetchAsync to the CPU device)
//
// On a kernel without NPU/ATS both land near PCIe Gen3 x2 (~1.6 GB/s).  With the NPU bound and the
// driver using ATS they should read host memory over NVLink 2.0 (tens of GB/s).
//
// Build: nvcc -O3 -arch=sm_70 -o ats_bench ats_bench.cu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA error %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)

__global__ void read_bw(const float4* __restrict__ p, size_t n, float* sink) {
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
    for (; i < n; i += stride) {
        const float4 v = p[i];
        acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
    }
    if (acc.x == 12345.678f && acc.y == 0.f) sink[0] = acc.x;
}

static double time_read(const float4* p, size_t n, float* sink, int iters) {
    const int threads = 256;
    int blocks = (int) ((n + threads - 1) / threads);
    if (blocks > 4096) blocks = 4096;
    read_bw<<<blocks, threads>>>(p, n, sink);
    CK(cudaDeviceSynchronize());
    cudaEvent_t a, b;
    CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    CK(cudaEventRecord(a));
    for (int i = 0; i < iters; ++i) read_bw<<<blocks, threads>>>(p, n, sink);
    CK(cudaEventRecord(b));
    CK(cudaEventSynchronize(b));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, a, b));
    cudaEventDestroy(a); cudaEventDestroy(b);
    return (double) n * 16.0 * iters / (ms * 1e-3) / 1e9;
}

int main() {
    int dev = 0;
    CK(cudaSetDevice(dev));
    cudaDeviceProp prop;
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("device %d: %s  (managed=%d, concurrentManaged=%d, pageableAccess=%d)\n",
                dev, prop.name, prop.managedMemory, prop.concurrentManagedAccess,
                prop.pageableMemoryAccess);

    const size_t bytes = 128ull << 20;
    float* sink = nullptr;
    CK(cudaMalloc(&sink, 64));

    // (1) pinned + mapped host memory
    {
        float4* host = nullptr;
        CK(cudaHostAlloc((void**) &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
        for (size_t i = 0; i < bytes / 4; ++i) ((float*) host)[i] = 1.0f;
        float4* hdev = nullptr;
        CK(cudaHostGetDevicePointer((void**) &hdev, host, 0));
        std::printf("  pinned mapped host    %7.1f GB/s   (kernel read)\n",
                    time_read(hdev, bytes / 16, sink, 30));
        cudaFreeHost(host);
    }

    // (2) UVM managed memory, pages resident on the host
    {
        float4* m = nullptr;
        CK(cudaMallocManaged((void**) &m, bytes));
        for (size_t i = 0; i < bytes / 4; ++i) ((float*) m)[i] = 1.0f;   // fault in on CPU
        CK(cudaMemPrefetchAsync(m, bytes, cudaCpuDeviceId, 0));
        CK(cudaDeviceSynchronize());
        std::printf("  managed, host-resident %7.1f GB/s   (kernel read)\n",
                    time_read(m, bytes / 16, sink, 30));
        CK(cudaFree(m));
    }

    // reference: HBM
    {
        float4* d = nullptr;
        CK(cudaMalloc((void**) &d, bytes));
        CK(cudaMemset(d, 0, bytes));
        std::printf("  HBM (own)             %7.1f GB/s\n", time_read(d, bytes / 16, sink, 30));
        cudaFree(d);
    }
    return 0;
}
