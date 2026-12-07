#include <cstdio>
#include <curand_kernel.h>
__global__ void k(double* out){
  int off = threadIdx.x;               // step index used as curand offset
  curandStatePhilox4_32_10_t st;
  curand_init(1234ULL, 7ULL, (unsigned long long)off, &st);   // same (seed, subsequence)
  out[3*off+0]=curand_normal_double(&st);
  out[3*off+1]=curand_normal_double(&st);
  out[3*off+2]=curand_normal_double(&st);
}
int main(){ double *d,h[30]; cudaMalloc(&d,sizeof(h)); k<<<1,10>>>(d); cudaMemcpy(h,d,sizeof(h),cudaMemcpyDeviceToHost);
  for(int s=0;s<10;s++) printf("step(offset)=%d  e0=% .12f  e1=% .12f  e2=% .12f\n",s,h[3*s],h[3*s+1],h[3*s+2]); return 0;}
