// h2d_bench4.cu - separate the three paths that h2d_bench3 could not tell apart.
//
// h2d_bench3 gave 1.6 GB/s for a kernel reading mapped host memory, for cudaMemcpyAsync, and for cudaMemcpyPeer.
// That is the signature of PCIe Gen3 x2 carrying everything, but a peer copy also stages through host memory when
// peer access was never enabled, so the 1.6 GB/s peer number proves nothing on its own.  This one enables peer
// access first and then has a *kernel* read the peer's memory (no copy engine involved), so the link itself is
// measured.  Same for host memory: the kernel dereferences a mapped pinned buffer.
// Build: nvcc -O3 -arch=sm_70 -o h2d_bench4 h2d_bench4.cu

#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("CUDA error %s at line %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); std::exit(1); } } while (0)
#define TRY(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::printf("  [%s] -> %s\n", #x, cudaGetErrorString(e_)); cudaGetLastError(); } } while (0)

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

// Reads `p` once, returns GB/s.
static double kernel_read(const float4* p, size_t n, float* sink, int iters) {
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

int main(int argc, char** argv) {
    const int a = argc > 1 ? std::atoi(argv[1]) : 0;
    const int b = argc > 2 ? std::atoi(argv[2]) : 1;
    const size_t bytes = 128ull << 20;

    int numa_a = -1, numa_b = -1;
    CK(cudaDeviceGetAttribute(&numa_a, cudaDevAttrHostNumaId, a));
    CK(cudaDeviceGetAttribute(&numa_b, cudaDevAttrHostNumaId, b));
    std::printf("GPU %d (hostNuma %d) -> GPU %d (hostNuma %d)\n", a, numa_a, b, numa_b);

    int can = 0;
    CK(cudaDeviceCanAccessPeer(&can, a, b));
    std::printf("  canAccessPeer = %d\n", can);

    CK(cudaSetDevice(a));
    float4* da = nullptr;
    float* sink = nullptr;
    CK(cudaMalloc((void**) &da, bytes));
    CK(cudaMalloc((void**) &sink, 64));
    std::printf("  HBM read (own)        %7.1f GB/s\n", kernel_read(da, bytes / 16, sink, 30));

    if (can) {
        cudaError_t e = cudaDeviceEnablePeerAccess(b, 0);
        std::printf("  enablePeerAccess -> %s\n", cudaGetErrorString(e));
        cudaGetLastError();

        CK(cudaSetDevice(b));
        float4* db = nullptr;
        CK(cudaMalloc((void**) &db, bytes));
        CK(cudaSetDevice(a));

        if (e == cudaSuccess) {
            std::printf("  kernel read of peer   %7.1f GB/s   <- NVLink2 if tens of GB/s\n",
                        kernel_read(db, bytes / 16, sink, 30));

            cudaEvent_t t0, t1;
            CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
            CK(cudaEventRecord(t0));
            for (int i = 0; i < 10; ++i) CK(cudaMemcpyPeer(db, b, da, a, bytes));
            CK(cudaDeviceSynchronize());
            CK(cudaEventRecord(t1));
            CK(cudaEventSynchronize(t1));
            float ms = 0;
            CK(cudaEventElapsedTime(&ms, t0, t1));
            std::printf("  cudaMemcpyPeer        %7.1f GB/s   (with peer access on)\n",
                        (double) bytes * 10 / (ms * 1e-3) / 1e9);
        }
        CK(cudaSetDevice(b));
        CK(cudaFree(db));
        CK(cudaSetDevice(a));
    }

    // mapped host memory, read by the kernel: the AC922's NVLink2-to-CPU path, if it is there
    float4* host = nullptr;
    CK(cudaHostAlloc((void**) &host, bytes, cudaHostAllocMapped | cudaHostAllocPortable));
    for (size_t i = 0; i < bytes / 4; ++i) ((float*) host)[i] = 1.0f;
    float4* hdev = nullptr;
    CK(cudaHostGetDevicePointer((void**) &hdev, host, 0));
    std::printf("  kernel read of host   %7.1f GB/s   <- ATS over NVLink2 if tens of GB/s\n",
                kernel_read(hdev, bytes / 16, sink, 30));
    return 0;
}
