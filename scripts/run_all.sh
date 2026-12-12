#!/bin/bash
set -e
cd "$(dirname "$0")/.."
B=bin/pfm_cuda_mpi
mkdir -p runs
cp -r inputs runs/
for n in 1 2 4; do mpirun --oversubscribe -np $n $B inputs/mpi_test.txt runs/mpi_np$n > runs/log_mpi_np$n.txt; done
mpirun -np 1 $B inputs/flat_interface.txt runs/flat_interface > runs/log_flat.txt
for f in inputs/gibbs_thomson_R*.txt inputs/growth_c*.txt; do
  n=$(basename $f .txt)
  mpirun -np 1 $B $f runs/$n > runs/log_$n.txt
done
mpirun -np 2 $B inputs/ripening.txt runs/ripening > runs/log_ripening.txt
python3 scripts/pack_frames.py runs/ripening runs/ripening_packed
python3 scripts/analysis.py runs .
python3 scripts/ripening_large.py runs/ripening_packed inputs/ripening.txt docs/figures results
