#include <stdio.h>
#include <string.h>
#include "pfm.h"

int read_params(const char *fname, Params *p)
{
  FILE *f = fopen(fname, "r");
  if (!f) return 0;
  struct { const char *key; int *i; double *d; int seen; } t[] = {
    {"nx", &p->Nx, NULL, 0}, {"ny", &p->Ny, NULL, 0},
    {"dx", NULL, &p->dx, 0}, {"dy", NULL, &p->dy, 0}, {"dt", NULL, &p->dt, 0},
    {"threads_x", &p->threads_x, NULL, 0}, {"threads_y", &p->threads_y, NULL, 0},
    {"output_every", &p->output_every, NULL, 0}, {"num_steps", &p->num_steps, NULL, 0},
    {"stats_every", &p->stats_every, NULL, 1},
    {"shape", &p->shape, NULL, 0},
    {"n_particles", &p->n_particles, NULL, 1}, {"seed", &p->seed, NULL, 1},
    {"c_matrix", NULL, &p->c_matrix, 0}, {"radius", NULL, &p->radius, 0},
    {"A", NULL, &p->A, 0}, {"B", NULL, &p->B, 0}, {"P", NULL, &p->P, 0},
    {"kappa_c", NULL, &p->kappa_c, 0}, {"kappa_phi", NULL, &p->kappa_phi, 0},
    {"mobility_phi", NULL, &p->mobility_phi, 0}, {"mobility_c", NULL, &p->mobility_c, 0},
  };
  int n = sizeof(t) / sizeof(t[0]);
  p->stats_every = 0;
  p->n_particles = 0;
  p->seed = 1;
  char key[128];
  double v;
  while (fscanf(f, "%127s %lf", key, &v) == 2) {
    int k;
    for (k = 0; k < n; k++)
      if (!strcmp(key, t[k].key)) break;
    if (k == n) { fprintf(stderr, "ERROR: unknown parameter '%s' in %s\n", key, fname); fclose(f); return 0; }
    if (t[k].i) *t[k].i = (int)v; else *t[k].d = v;
    t[k].seen = 1;
  }
  fclose(f);
  if (p->stats_every <= 0) p->stats_every = p->output_every;
  for (int k = 0; k < n; k++)
    if (!t[k].seen) { fprintf(stderr, "ERROR: parameter '%s' missing in %s\n", t[k].key, fname); return 0; }
  return 1;
}
