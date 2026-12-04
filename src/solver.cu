#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <mpi.h>
#include "pfm.h"
#include "cuda_check.h"
#include "kernels.cuh"

static void exchange_halo(double *f_d, double *send, double *recv, const Decomp *d)
{
  int ny = d->ny, nx = d->nx;
  CHECK(cudaMemcpy(send, f_d + 1 * ny, ny * sizeof(double), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(send + ny, f_d + (nx - 2) * ny, ny * sizeof(double), cudaMemcpyDeviceToHost));
  MPI_Sendrecv(send, ny, MPI_DOUBLE, d->top, 0, recv + ny, ny, MPI_DOUBLE, d->bottom, 0,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  MPI_Sendrecv(send + ny, ny, MPI_DOUBLE, d->bottom, 1, recv, ny, MPI_DOUBLE, d->top, 1,
               MPI_COMM_WORLD, MPI_STATUS_IGNORE);
  CHECK(cudaMemcpy(f_d, recv, ny * sizeof(double), cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(f_d + (nx - 1) * ny, recv + ny, ny * sizeof(double), cudaMemcpyHostToDevice));
}

static void output(int step, int write, const double *phi_d, const double *c_d, double *phi, double *c,
                   double *phi_g, double *c_g, const Params *p, const Decomp *d, const char *outdir, FILE *stats)
{
  size_t n = (size_t)d->nx * d->ny, inner = (size_t)(d->nx - 2) * d->ny;
  CHECK(cudaMemcpy(phi, phi_d, n * sizeof(double), cudaMemcpyDeviceToHost));
  CHECK(cudaMemcpy(c, c_d, n * sizeof(double), cudaMemcpyDeviceToHost));
  MPI_Gather(phi + d->ny, (int)inner, MPI_DOUBLE, phi_g, (int)inner, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  MPI_Gather(c + d->ny, (int)inner, MPI_DOUBLE, c_g, (int)inner, MPI_DOUBLE, 0, MPI_COMM_WORLD);
  if (d->rank != 0) return;

  if (write) {
    write_field(outdir, "phi", step, phi_g, p->Nx, p->Ny);
    write_field(outdir, "c", step, c_g, p->Nx, p->Ny);
  }
  double sum_c = 0.0, sum_phi = 0.0;
  for (size_t k = 0; k < (size_t)p->Nx * p->Ny; k++) { sum_c += c_g[k]; sum_phi += phi_g[k]; }
  double N = (double)p->Nx * p->Ny;
  fprintf(stats, "%d %.10e %.17e %.17e\n", step, step * p->dt, sum_c / N, sum_phi / N);
  fflush(stats);
  if (write) printf("step %9d  t = %10.4f  mean c = %.15f\n", step, step * p->dt, sum_c / N);
  fflush(stdout);
}

extern "C" void run_solver(double *phi, double *c, const Params *p, const Decomp *d, const char *outdir)
{
  int ndev = 0;
  CHECK(cudaGetDeviceCount(&ndev));
  CHECK(cudaSetDevice(d->rank % ndev));

  size_t n = (size_t)d->nx * d->ny, bytes = n * sizeof(double);
  double *phi_d, *phi_new_d, *c_d, *c_new_d, *mu_d;
  CHECK(cudaMalloc(&phi_d, bytes));
  CHECK(cudaMalloc(&phi_new_d, bytes));
  CHECK(cudaMalloc(&c_d, bytes));
  CHECK(cudaMalloc(&c_new_d, bytes));
  CHECK(cudaMalloc(&mu_d, bytes));
  CHECK(cudaMemcpy(phi_d, phi, bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(c_d, c, bytes, cudaMemcpyHostToDevice));
  CHECK(cudaMemset(mu_d, 0, bytes));

  double *send, *recv;
  CHECK(cudaMallocHost(&send, 2 * d->ny * sizeof(double)));
  CHECK(cudaMallocHost(&recv, 2 * d->ny * sizeof(double)));

  double *phi_g = NULL, *c_g = NULL;
  FILE *stats = NULL;
  if (d->rank == 0) {
    phi_g = (double *)malloc((size_t)p->Nx * p->Ny * sizeof(double));
    c_g = (double *)malloc((size_t)p->Nx * p->Ny * sizeof(double));
    char fname[1024];
    snprintf(fname, sizeof(fname), "%s/stats.txt", outdir);
    stats = fopen(fname, "w");
    fprintf(stats, "# step time mean_c mean_phi\n");
  }

  dim3 threads(p->threads_x, p->threads_y);
  dim3 blocks((d->nx + threads.x - 1) / threads.x, (d->ny + threads.y - 1) / threads.y);

  exchange_halo(phi_d, send, recv, d);
  exchange_halo(c_d, send, recv, d);
  output(0, 1, phi_d, c_d, phi, c, phi_g, c_g, p, d, outdir, stats);

  double t0 = MPI_Wtime();
  for (int step = 1; step <= p->num_steps; step++) {
    update_phi<<<blocks, threads>>>(phi_new_d, phi_d, c_d, d->nx, d->ny, p->dx, p->dy, p->dt,
                                    p->A, p->B, p->P, p->kappa_phi, p->mobility_phi);
    CHECK_KERNEL();
    chemical_potential<<<blocks, threads>>>(mu_d, phi_d, c_d, d->nx, d->ny, p->dx, p->dy,
                                            p->A, p->B, p->kappa_c);
    CHECK_KERNEL();
    exchange_halo(mu_d, send, recv, d);
    update_c<<<blocks, threads>>>(c_new_d, c_d, mu_d, d->nx, d->ny, p->dx, p->dy, p->dt, p->mobility_c);
    CHECK_KERNEL();
    exchange_halo(phi_new_d, send, recv, d);
    exchange_halo(c_new_d, send, recv, d);

    double *tmp = phi_d; phi_d = phi_new_d; phi_new_d = tmp;
    tmp = c_d; c_d = c_new_d; c_new_d = tmp;

    if (step % p->output_every == 0 || step % p->stats_every == 0)
      output(step, step % p->output_every == 0, phi_d, c_d, phi, c, phi_g, c_g, p, d, outdir, stats);
  }
  CHECK(cudaDeviceSynchronize());
  double t1 = MPI_Wtime();
  if (d->rank == 0) {
    printf("%d steps in %.2f s\n", p->num_steps, t1 - t0);
    fclose(stats);
    free(phi_g);
    free(c_g);
  }

  cudaFree(phi_d); cudaFree(phi_new_d); cudaFree(c_d); cudaFree(c_new_d); cudaFree(mu_d);
  cudaFreeHost(send); cudaFreeHost(recv);
}
