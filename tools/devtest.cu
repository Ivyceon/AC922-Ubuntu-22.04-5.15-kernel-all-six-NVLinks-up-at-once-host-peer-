#include <stdio.h>
#include <cuda_runtime.h>
int main(){
  int n=0; cudaGetDeviceCount(&n);
  printf("device count = %d\n", n);
  for(int i=0;i<n;i++){
    cudaDeviceProp p; cudaGetDeviceProperties(&p,i);
    printf("  GPU%d: %s  sm_%d%d  %.0f MB  ", i, p.name, p.major, p.minor, p.totalGlobalMem/1048576.0);
    int peer_ok=0; for(int j=0;j<n;j++){ if(i==j) continue; int can=0; if(cudaDeviceCanAccessPeer(&can,i,j)==cudaSuccess && can) peer_ok++; }
    printf("p2p_peers=%d\n", peer_ok);
  }
  return 0;
}
