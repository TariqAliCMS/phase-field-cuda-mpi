#include <math.h>
#include "pfm.h"

static double uniform(unsigned long long *s)
{
  *s = *s * 6364136223846793005ULL + 1442695040888963407ULL;
  return (double)(*s >> 11) / 9007199254740992.0;
}

static double periodic(double d, double L)
{
  return d - L * floor(d / L + 0.5);
}

void initial_condition(double *phi, double *c, const Params *p, const Decomp *d)
{
  double Lx = p->Nx * p->dx, Ly = p->Ny * p->dy;
  int np = p->shape == 2 ? p->n_particles : 1;
  double px[4096], py[4096], pr[4096];
  unsigned long long s = (unsigned long long)p->seed;
  if (np > 4096) np = 4096;
  for (int k = 0; k < np; k++) {
    if (p->shape == 2) {
      px[k] = uniform(&s) * Lx;
      py[k] = uniform(&s) * Ly;
      pr[k] = p->radius * (0.6 + 0.8 * uniform(&s));
    } else {
      px[k] = 0.5 * Lx; py[k] = 0.5 * Ly; pr[k] = p->radius;
    }
  }
  for (int i = 1; i < d->nx - 1; i++) {
    double x = (d->rank * (d->nx - 2) + i - 1 + 0.5) * p->dx;
    for (int j = 0; j < d->ny; j++) {
      double y = (j + 0.5) * p->dy;
      int inside = 0;
      for (int k = 0; k < np && !inside; k++) {
        double ddx = periodic(x - px[k], Lx), ddy = periodic(y - py[k], Ly);
        double r = p->shape == 1 ? fabs(ddx) : sqrt(ddx * ddx + ddy * ddy);
        inside = r <= pr[k];
      }
      phi[j + i * d->ny] = inside ? 1.0 : 0.0;
      c[j + i * d->ny] = inside ? 1.0 : p->c_matrix;
    }
  }
}
