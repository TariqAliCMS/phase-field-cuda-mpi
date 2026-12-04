NVCC      ?= nvcc
MPICC     ?= mpicc
ARCH      ?= sm_86
CUDA_HOME ?= /usr/local/cuda
MPI_INC   ?= $(filter -I%,$(shell $(MPICC) --showme:compile 2>/dev/null || $(MPICC) -show))

CFLAGS    = -O2 -std=c99 -I$(CUDA_HOME)/include
NVFLAGS   = -O2 -arch=$(ARCH) $(MPI_INC)
LIBS      = -L$(CUDA_HOME)/lib64 -lcudart -lstdc++ -lm

BIN  = bin/pfm_cuda_mpi
OBJS = build/main.o build/read_params.o build/initial_condition.o build/write_output.o build/solver.o

$(BIN): $(OBJS)
	@mkdir -p bin
	$(MPICC) $(OBJS) $(LIBS) -o $@

build/%.o: src/%.c src/pfm.h
	@mkdir -p build
	$(MPICC) $(CFLAGS) -c $< -o $@

build/solver.o: src/solver.cu src/kernels.cuh src/cuda_check.h src/pfm.h
	@mkdir -p build
	$(NVCC) $(NVFLAGS) -c $< -o $@

clean:
	rm -rf build bin

.PHONY: clean
