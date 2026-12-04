#ifndef PFM_H
#define PFM_H

typedef struct {
  int Nx, Ny;
  double dx, dy, dt;
  int threads_x, threads_y;
  int output_every, stats_every, num_steps;
  int shape, n_particles, seed;
  double c_matrix, radius;
  double A, B, P;
  double kappa_c, kappa_phi;
  double mobility_phi, mobility_c;
} Params;

typedef struct {
  int rank, nprocs, top, bottom;
  int nx, ny;
} Decomp;

#ifdef __cplusplus
extern "C" {
#endif
int read_params(const char *fname, Params *p);
void initial_condition(double *phi, double *c, const Params *p, const Decomp *d);
void write_field(const char *outdir, const char *name, int step, const double *f, int Nx, int Ny);
void run_solver(double *phi, double *c, const Params *p, const Decomp *d, const char *outdir);
#ifdef __cplusplus
}
#endif

#endif
