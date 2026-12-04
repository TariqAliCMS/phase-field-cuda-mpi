#include <stdio.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <mpi.h>
#include "pfm.h"

int main(int argc, char *argv[])
{
  Params p;
  Decomp d;
  MPI_Init(&argc, &argv);
  MPI_Comm_size(MPI_COMM_WORLD, &d.nprocs);
  MPI_Comm_rank(MPI_COMM_WORLD, &d.rank);

  if (argc < 2) {
    if (d.rank == 0) fprintf(stderr, "usage: mpirun -np <n> %s <input_file> [output_dir]\n", argv[0]);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }
  const char *outdir = argc > 2 ? argv[2] : "output";

  if (!read_params(argv[1], &p)) MPI_Abort(MPI_COMM_WORLD, 1);
  if (p.Nx % d.nprocs != 0) {
    if (d.rank == 0) fprintf(stderr, "ERROR: nx = %d is not divisible by the number of ranks (%d)\n", p.Nx, d.nprocs);
    MPI_Abort(MPI_COMM_WORLD, 1);
  }

  d.nx = p.Nx / d.nprocs + 2;
  d.ny = p.Ny;
  d.top = (d.rank - 1 + d.nprocs) % d.nprocs;
  d.bottom = (d.rank + 1) % d.nprocs;

  if (d.rank == 0) {
    mkdir(outdir, 0777);
    printf("grid %d x %d on %d rank(s), %d x %d per rank (incl. halo)\n", p.Nx, p.Ny, d.nprocs, d.nx, d.ny);
  }
  MPI_Barrier(MPI_COMM_WORLD);

  double *phi = (double *)calloc((size_t)d.nx * d.ny, sizeof(double));
  double *c = (double *)calloc((size_t)d.nx * d.ny, sizeof(double));
  initial_condition(phi, c, &p, &d);

  run_solver(phi, c, &p, &d, outdir);

  free(phi);
  free(c);
  MPI_Finalize();
  return 0;
}
