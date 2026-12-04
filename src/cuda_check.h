#ifndef CUDA_CHECK_H
#define CUDA_CHECK_H
#include <stdio.h>
#include <mpi.h>

#define CHECK(call)                                                              \
  do {                                                                           \
    cudaError_t e_ = (call);                                                     \
    if (e_ != cudaSuccess) {                                                     \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,              \
              cudaGetErrorString(e_));                                           \
      MPI_Abort(MPI_COMM_WORLD, 1);                                              \
    }                                                                            \
  } while (0)

#define CHECK_KERNEL() CHECK(cudaGetLastError())

#endif
