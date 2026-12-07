// Diagnostic (not library code): dependence between the 3 Philox normals of
// step k and step k+lag when consecutive steps use curand_init offset =
// step*stride (same call sequence as micromag::gpu::philox_normal3).
// Reports linear corr(e_a(k), e_b(k+lag)) and corr of squares
// corr(e_a(k)^2, e_b(k+lag)^2) for all a,b in {x,y,z}, lag 0..6.
// Independent normals give 0 for both (noise ~ 1/sqrt(NS)).
#include <cstdio>
#include <cmath>
#include <vector>
#include <curand_kernel.h>
constexpr int NSTEP = 8;
__global__ void draw(double* out, int NS, unsigned long long stride) {
  int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= NS) return;
  for (int k = 0; k < NSTEP; ++k) {
    curandStatePhilox4_32_10_t st;
    curand_init(20261202ULL, (unsigned long long)s, (unsigned long long)k * stride, &st);
    double* o = out + ((size_t)s * NSTEP + k) * 3;
    o[0] = curand_normal_double(&st); o[1] = curand_normal_double(&st); o[2] = curand_normal_double(&st);
  }
}
int main() {
  const int NS = 1 << 22;
  std::vector<double> h((size_t)NS * NSTEP * 3);
  double* d; cudaMalloc(&d, h.size() * sizeof(double));
  for (unsigned long long stride : {1ull, 3ull, 8ull}) {
    draw<<<(NS + 255) / 256, 256>>>(d, NS, stride);
    cudaMemcpy(h.data(), d, h.size() * sizeof(double), cudaMemcpyDeviceToHost);
    printf("stride %llu  (NS=%d samples, noise ~%.1e)\n", stride, NS, 1.0 / sqrt((double)NS));
    const char* c = "xyz";
    for (int lag = 0; lag <= 6; ++lag) {
      double worst_lin = 0, worst_sq = 0; char wl[16] = "", ws[16] = "";
      for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) {
        if (lag == 0 && b <= a) continue;
        double sl = 0, sa2 = 0, sb2 = 0, sq = 0, qa = 0, qb = 0, qa2 = 0, qb2 = 0; long n = 0;
        for (int s = 0; s < NS; ++s) for (int k = 0; k + lag < NSTEP; ++k) {
          double x = h[((size_t)s * NSTEP + k) * 3 + a], y = h[((size_t)s * NSTEP + k + lag) * 3 + b];
          sl += x * y; sa2 += x * x; sb2 += y * y;
          double X = x * x, Y = y * y; sq += X * Y; qa += X; qb += Y; qa2 += X * X; qb2 += Y * Y; ++n;
        }
        double lin = sl / sqrt(sa2 * sb2);
        double cov = sq / n - (qa / n) * (qb / n);
        double sqc = cov / sqrt((qa2 / n - (qa / n) * (qa / n)) * (qb2 / n - (qb / n) * (qb / n)));
        if (fabs(lin) > fabs(worst_lin)) { worst_lin = lin; snprintf(wl, 16, "%c%c", c[a], c[b]); }
        if (fabs(sqc) > fabs(worst_sq)) { worst_sq = sqc; snprintf(ws, 16, "%c%c", c[a], c[b]); }
      }
      printf("  lag %d: max|lin corr| = %+.4f (%s)   max|corr of squares| = %+.4f (%s)\n",
             lag, worst_lin, wl, worst_sq, ws);
    }
  }
  return 0;
}
