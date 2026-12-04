#ifndef KERNELS_CUH
#define KERNELS_CUH

__device__ __forceinline__ int wrap(int j, int n) { return j < 0 ? j + n : (j >= n ? j - n : j); }

__global__ void update_phi(double *phi_new, const double *phi, const double *c, int nx, int ny,
                           double dx, double dy, double dt, double A, double B, double P,
                           double kappa_phi, double L)
{
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  int j = threadIdx.y + blockIdx.y * blockDim.y;
  if (i < 1 || i > nx - 2 || j >= ny) return;
  int id = j + i * ny;
  int n = wrap(j + 1, ny), s = wrap(j - 1, ny);

  double p0 = phi[id], c0 = c[id];
  double lap = (phi[id + ny] + phi[id - ny] - 2.0 * p0) / (dx * dx)
             + (phi[n + i * ny] + phi[s + i * ny] - 2.0 * p0) / (dy * dy);
  double dfdphi = 30.0 * p0 * p0 * (1.0 - p0) * (1.0 - p0) * (B * (1.0 - c0) * (1.0 - c0) - A * c0 * c0)
                + 2.0 * P * p0 * (1.0 - p0) * (1.0 - 2.0 * p0);
  phi_new[id] = p0 - L * dt * (dfdphi - 2.0 * kappa_phi * lap);
}

__global__ void chemical_potential(double *mu, const double *phi, const double *c, int nx, int ny,
                                   double dx, double dy, double A, double B, double kappa_c)
{
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  int j = threadIdx.y + blockIdx.y * blockDim.y;
  if (i < 1 || i > nx - 2 || j >= ny) return;
  int id = j + i * ny;
  int n = wrap(j + 1, ny), s = wrap(j - 1, ny);

  double p0 = phi[id], c0 = c[id];
  double h = p0 < 0.0 ? 0.0 : (p0 > 1.0 ? 1.0 : p0 * p0 * p0 * (10.0 - 15.0 * p0 + 6.0 * p0 * p0));
  double lap = (c[id + ny] + c[id - ny] - 2.0 * c0) / (dx * dx)
             + (c[n + i * ny] + c[s + i * ny] - 2.0 * c0) / (dy * dy);
  mu[id] = 2.0 * A * c0 * (1.0 - h) - 2.0 * B * (1.0 - c0) * h - 2.0 * kappa_c * lap;
}

__global__ void update_c(double *c_new, const double *c, const double *mu, int nx, int ny,
                         double dx, double dy, double dt, double M)
{
  int i = threadIdx.x + blockIdx.x * blockDim.x;
  int j = threadIdx.y + blockIdx.y * blockDim.y;
  if (i < 1 || i > nx - 2 || j >= ny) return;
  int id = j + i * ny;
  int n = wrap(j + 1, ny), s = wrap(j - 1, ny);

  double m0 = mu[id];
  double jxp = -M * (mu[id + ny] - m0) / dx;
  double jxm = -M * (m0 - mu[id - ny]) / dx;
  double jyp = -M * (mu[n + i * ny] - m0) / dy;
  double jym = -M * (m0 - mu[s + i * ny]) / dy;
  c_new[id] = c[id] - dt * ((jxp - jxm) / dx + (jyp - jym) / dy);
}

#endif
