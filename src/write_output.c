#include <stdio.h>
#include "pfm.h"

void write_field(const char *outdir, const char *name, int step, const double *f, int Nx, int Ny)
{
  char fname[1024];
  snprintf(fname, sizeof(fname), "%s/%s_%08d.dat", outdir, name, step);
  FILE *fw = fopen(fname, "w");
  if (!fw) { fprintf(stderr, "ERROR: cannot write %s\n", fname); return; }
  for (int i = 0; i < Nx; i++) {
    for (int j = 0; j < Ny; j++)
      fprintf(fw, "%.15e%c", f[j + i * Ny], j == Ny - 1 ? '\n' : ' ');
  }
  fclose(fw);
}
