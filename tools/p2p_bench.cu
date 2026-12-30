// p2p_bench.cu — measure what actually flows between GPUs and between host and GPU.
// Prints GB/s for: peer copy (both directions) and pinned host<->device.
// Built for sm_70 (V100). Nothing here writes outside its own buffers.

#include <cstdio>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdlib>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    printf("  !! %s -> %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)

static float ms_of(cudaEvent_t a, cudaEvent_t b) { float m = 0; cudaEventElapsedTime(&m, a, b); return m; }

static double timed(int dev_from, int dev_to, void * dst, const void * src, size_t n, int reps) {
    std::vector<double> v;
    cudaSetDevice(dev_from);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b);
    for (int i = 0; i < reps; ++i) {
        cudaEventRecord(a);
        cudaMemcpyPeer(dst, dev_to, src, dev_from, n);
        cudaEventRecord(b);
        cudaEventSynchronize(b);
        v.push_back(ms_of(a, b));
    }
    cudaEventDestroy(a); cudaEventDestroy(b);
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main() {
    int n = 0;
    CK(cudaGetDeviceCount(&n));
    printf("devices: %d\n", n);
    for (int i = 0; i < n; ++i) {
        cudaDeviceProp p; cudaGetDeviceProperties(&p, i);
        printf("  %d: %s  sm_%d%d\n", i, p.name, p.major, p.minor);
    }
    if (n < 2) return 0;

    // peer access, as the driver reports it
    printf("\npeer access (cudaDeviceCanAccessPeer):\n");
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            if (i == j) continue;
            int can = 0; cudaDeviceCanAccessPeer(&can, i, j);
            if (j == i + 1 || (i == 0 && j == n - 1))
                printf("  %d -> %d : %s\n", i, j, can ? "yes" : "no");
        }

    const size_t N = 256ull << 20;   // 256 MB
    void *a = nullptr, *b = nullptr;
    cudaSetDevice(0); CK(cudaMalloc(&a, N));
    cudaSetDevice(1); CK(cudaMalloc(&b, N));
    cudaSetDevice(0); cudaMemset(a, 1, N);
    cudaSetDevice(1); cudaMemset(b, 2, N);

    printf("\npeer copy 256 MB (median of 5):\n");
    for (int i = 0; i < n; ++i)
        for (int j = i + 1; j < n; ++j) {
            void *src = (i == 0) ? a : (i == 1 ? b : nullptr);
            void *dst = (j == 0) ? a : (j == 1 ? b : nullptr);
            if (!src || !dst) continue;
            double m1 = timed(i, j, dst, src, N, 5);
            double m2 = timed(j, i, src, dst, N, 5);
            printf("  gpu%d -> gpu%d : %7.1f GB/s   (%.2f ms)\n", i, j, N / (m1 * 1e6), m1);
            printf("  gpu%d -> gpu%d : %7.1f GB/s   (%.2f ms)\n", j, i, N / (m2 * 1e6), m2);
        }

    // pinned host <-> device, 1 GB, the number that tells whether host NVLink is up
    const size_t HN = 1ull << 30;
    void *h = nullptr;
    CK(cudaHostAlloc(&h, HN, cudaHostAllocDefault));
    memset(h, 0, HN);
    void *d = nullptr;
    cudaSetDevice(0); CK(cudaMalloc(&d, HN));
    printf("\npinned host <-> gpu0, 1 GB (median of 5):\n");
    {
        std::vector<double> v;
        cudaEvent_t e1, e2; cudaEventCreate(&e1); cudaEventCreate(&e2);
        for (int i = 0; i < 5; ++i) {
            cudaEventRecord(e1);
            cudaMemcpy(d, h, HN, cudaMemcpyHostToDevice);
            cudaEventRecord(e2); cudaEventSynchronize(e2);
            v.push_back(ms_of(e1, e2));
        }
        std::sort(v.begin(), v.end());
        printf("  H2D : %6.2f GB/s  (%.1f ms)\n", HN / (v[2] * 1e6), v[2]);
        v.clear();
        for (int i = 0; i < 5; ++i) {
            cudaEventRecord(e1);
            cudaMemcpy(h, d, HN, cudaMemcpyDeviceToHost);
            cudaEventRecord(e2); cudaEventSynchronize(e2);
            v.push_back(ms_of(e1, e2));
        }
        std::sort(v.begin(), v.end());
        printf("  D2H : %6.2f GB/s  (%.1f ms)\n", HN / (v[2] * 1e6), v[2]);
    }
    return 0;
}
