# Phase-Field Precipitation on GPUs with CUDA + MPI

![language](https://img.shields.io/badge/code-CUDA%20%2B%20MPI%20%2B%20C-blue)
![model](https://img.shields.io/badge/model-Allen--Cahn%20%2B%20Cahn--Hilliard-orange)
![validated](https://img.shields.io/badge/validated-Gibbs--Thomson%20%7C%20growth%20theory%20%7C%20LSW-success)

A phase-field model of precipitate growth and coarsening that runs on one or several GPUs.
The domain is split into slabs, one per MPI rank, and each rank runs its slab on its own GPU.
The code is checked against three exact results: identical answers on any number of ranks,
the Gibbs–Thomson equation, and the exact solution for diffusion-controlled growth. On two
GPUs it runs 1.95 times faster than on one, and a 2048 × 2048 ripening run reproduces the
LSW coarsening law ⟨R⟩³ ∝ t.

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/6240dd67245613bd5ebf8a5475096e4e291e7867/docs/figures/ripening.gif" width="90%"></p>
<p align="center"><em>Ostwald ripening on a 2048 × 2048 grid, run on 2 GPUs: 1112 precipitates coarsen to 242. Left: phase field φ (white: matrix, red: precipitate). The black band is the diffuse interface, 0 &lt; φ &lt; 1. Right: composition c, showing the diffusion field (cream: initial matrix composition, blue: solute-depleted matrix, red: precipitate). Lighter patches in the blue are solute released by dissolving small precipitates.</em></p>

## Results

### 1. Same answer on any number of MPI ranks

Running the same simulation on 1, 2 and 4 MPI ranks gives bit-for-bit identical fields
(maximum difference exactly 0), so the halo exchange between slabs is exact. Solute is
conserved to 5 × 10⁻¹³ over a million steps.

### 2. Supersaturation controls the growth rate

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/6240dd67245613bd5ebf8a5475096e4e291e7867/docs/figures/growth_movie.gif" width="100%"></p>
<p align="center"><em>One precipitate growing in matrices of supersaturation c₀ = 0.1 to 0.5, all at the same time.
Top: phase field φ. The black band is the diffuse interface. Bottom: composition c; the blue halo is the diffusion field, the solute-depleted zone around the precipitate.</em></p>

<p align="center">
<img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/6240dd67245613bd5ebf8a5475096e4e291e7867/docs/figures/growth_r2.png" width="48%">
<img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/6240dd67245613bd5ebf8a5475096e4e291e7867/docs/figures/growth_rate.png" width="48%">
</p>

A single precipitate (R₀ = 6) grows in matrices with supersaturation c₀ = 0.1 to 0.5.
**R² − R₀² rises linearly in time**, the signature of diffusion-controlled growth, and the
slope increases steeply with supersaturation. The growth constant λ in R = λ√(Dt) is
compared with the exact solution for a growing cylinder (Ω = c₀, D = 2AM):

```math
\Omega = \frac{\lambda^2}{4}\ e^{\lambda^2/4}\ E_1\left(\frac{\lambda^2}{4}\right)
```


| c₀ | λ simulation | λ theory | difference |
|---|---|---|---|
| 0.1 | 0.213 | 0.369 | −42 % |
| 0.2 | 0.586 | 0.629 | −7 % |
| 0.3 | 0.889 | 0.898 | −1.0 % |
| 0.4 | 1.218 | 1.201 | +1.4 % |
| 0.5 | 1.613 | 1.562 | +3.2 % |

At c₀ ≥ 0.3 the simulation follows the theory within 3 %. At low supersaturation the
precipitate stays small (R ≈ 7 at c₀ = 0.1), and the curvature of its interface raises the
matrix composition at the interface by σ/2R ≈ 0.07, which removes most of the driving
force. The theory assumes a flat interface and does not contain this effect, so the
simulation grows more slowly, as it should.

### 3. Gibbs–Thomson equation

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/6240dd67245613bd5ebf8a5475096e4e291e7867/docs/figures/gibbs_thomson.png" width="55%"></p>

A precipitate of radius R is in equilibrium with the matrix only at the chemical
potential μ = σ/R. The interface energy σ = 0.972 is measured independently, from a
flat interface, and six precipitates of different size are relaxed to equilibrium.
The simulated μ agrees with σ/R within **0.3–2.3 %**; the largest difference is for the
smallest precipitate, whose radius is only three times the interface width.

### 4. Ostwald ripening on 2048 × 2048

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/6240dd67245613bd5ebf8a5475096e4e291e7867/docs/figures/ripening_snapshots.png" width="100%"></p>
<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/6240dd67245613bd5ebf8a5475096e4e291e7867/docs/figures/ripening_kinetics.png" width="100%"></p>

1600 precipitates of random size and position are placed on a 2048 × 2048 grid (819 × 819
length units); where they overlap they merge, leaving 1112. The run takes 5 million steps
(t = 1000) on 2 GPUs, in 1 h 44 min. Small precipitates dissolve and their solute is carried
to the large ones.

- **(a)** The number of precipitates falls from 1112 to 242.
- **(b)** For t ≥ 200 the cube of the mean radius grows linearly in time, as the
  Lifshitz–Slyozov–Wagner (LSW) theory of coarsening predicts: d⟨R⟩³/dt = 1.31 (R² = 0.990),
  and starting the fit anywhere between t = 200 and 400 changes the rate by less than 7 %.
  ⟨R⟩ grows from 5.1 to 12.1.
- **(c)** The radius distributions at t = 400 to 1000, scaled by ⟨R⟩, fall on one curve:
  the growth is self-similar. The distribution is wider and flatter than the LSW curve,
  because LSW assumes a vanishing precipitate fraction while here the precipitates cover 18 %
  of the area.

Solute is conserved to 3 × 10⁻¹¹ over the whole run.

### 5. Multi-GPU performance

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/6240dd67245613bd5ebf8a5475096e4e291e7867/docs/figures/scaling.png" width="85%"></p>

Measured on RTX 3090 GPUs, one MPI rank per GPU, 5000 steps, median of three runs.

| test | grid | GPUs | time per step | speed-up / efficiency |
|---|---|---|---|---|
| strong scaling | 4096 × 4096 | 1 | 8.88 ms | 1.00 |
| strong scaling | 4096 × 4096 | 2 | 4.55 ms | **1.95× (98 %)** |
| weak scaling | 4096 × 4096 | 1 | 8.88 ms | 100 % |
| weak scaling | 8192 × 4096 | 2 | 9.23 ms | **96 %** |

Splitting the same 4096 × 4096 problem over two GPUs halves the run time to within 2.5 %.
Doubling the problem together with the number of GPUs keeps the time per step within 4 %.
Only the halo rows (two rows of the slab per field) are exchanged between GPUs, so the
communication cost is small next to the computation. One GPU updates 1.9 × 10⁹ grid cells
per second.

## Build and run

Requirements: CUDA toolkit, an MPI library (OpenMPI or MPICH), and Python 3 with numpy,
scipy, matplotlib and pillow for the analysis.

```bash
make ARCH=sm_86                       # set ARCH to your GPU (sm_70, sm_80, sm_86, sm_89, ...)
mpirun -np 1 bin/pfm_cuda_mpi inputs/growth_c0.3.txt output
mpirun -np 2 bin/pfm_cuda_mpi inputs/ripening.txt output   # nx must be divisible by the rank count
```

With several GPUs in a node, rank *r* uses GPU *r* mod (number of GPUs).
To reproduce every result and figure in this README:

```bash
pip install -r requirements.txt
scripts/run_all.sh                    # the 2048 × 2048 ripening run alone takes ~1.7 h on 2 RTX 3090s
```

### Input file

| key | meaning |
|---|---|
| `nx`, `ny`, `dx`, `dy`, `dt` | grid size, spacing and time step |
| `threads_x`, `threads_y` | CUDA block size |
| `num_steps`, `output_every`, `stats_every` | run length, field output interval, statistics interval |
| `shape` | 0 = one circle, 1 = flat slab, 2 = random precipitates (`n_particles`, `seed`) |
| `c_matrix`, `radius` | initial matrix composition and precipitate radius |
| `A`, `B`, `P` | free-energy coefficients |
| `kappa_c`, `kappa_phi` | gradient-energy coefficients |
| `mobility_phi`, `mobility_c` | L and M |

The scheme is explicit: with Δx = 0.4 and unit coefficients the stability limit is
Δt ≈ 3.9 × 10⁻⁴, and the inputs use Δt = 2–3 × 10⁻⁴.

### Output

`output/phi_<step>.dat` and `output/c_<step>.dat` (full fields, text) and
`output/stats.txt` (step, time, mean c, mean φ).

## Files

| path | contents |
|---|---|
| `src/main.c` | MPI set-up and domain decomposition |
| `src/solver.cu` | GPU time loop, halo exchange, output |
| `src/kernels.cuh` | CUDA kernels for φ, μ and c |
| `src/initial_condition.c` | circle, slab and random-precipitate initial states |
| `src/read_params.c`, `src/write_output.c` | input and output |
| `inputs/` | input files for every result above |
| `scripts/analysis.py` | MPI identity, Gibbs–Thomson and growth analysis and figures |
| `scripts/ripening_large.py` | ripening statistics, LSW test, snapshots and movie |
| `scripts/pack_frames.py` | converts text snapshots to compressed `.npz` |
| `scripts/scaling.py` | strong and weak scaling figure from `results/scaling.csv` |
| `results/*.csv` | numbers behind every figure and table |

## Author

Tariq Ali, Computational Materials Science Lab, School of Materials Science and Engineering,
Kookmin University, Seoul.
