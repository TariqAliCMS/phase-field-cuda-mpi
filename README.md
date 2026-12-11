# Phase-Field Precipitation on GPUs with CUDA + MPI

![language](https://img.shields.io/badge/code-CUDA%20%2B%20MPI%20%2B%20C-blue)
![model](https://img.shields.io/badge/model-Allen--Cahn%20%2B%20Cahn--Hilliard-orange)
![validated](https://img.shields.io/badge/validated-Gibbs--Thomson%20%7C%20growth%20theory-success)

A phase-field model of precipitate growth and coarsening that runs on one or several GPUs.
The domain is split into slabs, one per MPI rank, and each rank runs its slab on its own GPU.
The code is checked against three exact results: identical answers on any number of ranks,
the Gibbs–Thomson equation, and the exact solution for diffusion-controlled growth.

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/7a5a90c7e44793f7e6ffa69573715d7e6142ded4/docs/figures/ripening.gif" width="50%"></p>
<p align="center"><em>Ostwald ripening of 100 precipitates: large precipitates grow at the expense of small ones. Top: phase field φ (white: matrix, red: precipitate). Bottom: composition c (pale yellow: initial matrix composition, white: solute-depleted matrix, red: precipitate; blue band: diffuse interface, 0 &lt; φ &lt; 1).</em></p>

## Model

The order parameter φ (0 = matrix, 1 = precipitate) and the composition c evolve as

```math
\frac{\partial \phi}{\partial t} = -L\left(\frac{\partial f}{\partial \phi} - 2\kappa_\phi \nabla^2\phi\right)
```

```math
\frac{\partial c}{\partial t} = \nabla\cdot\left(M \nabla\mu\right), \qquad \mu = \frac{\partial f}{\partial c} - 2\kappa_c\nabla^2 c
```

with the free energy density

```math
f(c,\phi) = A c^2 \left[1-h(\phi)\right] + B (1-c)^2 h(\phi) + P \phi^2(1-\phi)^2, \qquad h(\phi) = \phi^3(10 - 15\phi + 6\phi^2)
```

The matrix is stable at c = 0 and the precipitate at c = 1. Space is discretised with
second-order finite differences, time with explicit Euler, and the composition update is
written in flux form so that solute is conserved to machine precision.

## Results

### 1. Same answer on any number of MPI ranks

Running the same simulation on 1, 2 and 4 MPI ranks gives bit-for-bit identical fields
(maximum difference exactly 0), so the halo exchange between slabs is exact. Solute is
conserved to 5 × 10⁻¹³ over a million steps.

### 2. Supersaturation controls the growth rate

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/7a5a90c7e44793f7e6ffa69573715d7e6142ded4/docs/figures/growth_movie.gif" width="100%"></p>
<p align="center"><em>One precipitate growing in matrices of supersaturation c₀ = 0.1 to 0.5, all at the same time.
Top: phase field φ. Bottom: composition c; the white ring is the solute-depleted zone around the precipitate and the blue band is the diffuse interface.</em></p>

<p align="center">
<img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/7a5a90c7e44793f7e6ffa69573715d7e6142ded4/docs/figures/growth_r2.png" width="48%">
<img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/7a5a90c7e44793f7e6ffa69573715d7e6142ded4/docs/figures/growth_rate.png" width="48%">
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

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/7a5a90c7e44793f7e6ffa69573715d7e6142ded4/docs/figures/gibbs_thomson.png" width="55%"></p>

A precipitate of radius R is in equilibrium with the matrix only at the chemical
potential μ = σ/R. The interface energy σ = 0.972 is measured independently, from a
flat interface, and six precipitates of different size are relaxed to equilibrium.
The simulated μ agrees with σ/R within **0.3–2.3 %**; the largest difference is for the
smallest precipitate, whose radius is only three times the interface width.

### 4. Ostwald ripening

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/7a5a90c7e44793f7e6ffa69573715d7e6142ded4/docs/figures/ripening_snapshots.png" width="100%"></p>
<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/7a5a90c7e44793f7e6ffa69573715d7e6142ded4/docs/figures/ripening_kinetics.png" width="85%"></p>

100 precipitates of random size and position are placed on a 512 × 512 grid; where they
overlap they merge, leaving 76. Small precipitates dissolve and their solute is carried to
the large ones. The number of precipitates falls from 76 to 28, the mean radius grows from
5.2 to 8.8, and the total free energy decreases throughout. Solute is conserved to
6 × 10⁻¹².

## Build and run

Requirements: CUDA toolkit, an MPI library (OpenMPI or MPICH), and Python 3 with numpy,
scipy, matplotlib and pillow for the analysis.

```bash
make ARCH=sm_86                       # set ARCH to your GPU (sm_70, sm_80, sm_86, sm_89, ...)
mpirun -np 1 bin/pfm_cuda_mpi inputs/growth_c0.3.txt output
mpirun -np 4 bin/pfm_cuda_mpi inputs/ripening.txt output   # nx must be divisible by the rank count
```

With several GPUs in a node, rank *r* uses GPU *r* mod (number of GPUs).
To reproduce every result and figure in this README:

```bash
pip install -r requirements.txt
scripts/run_all.sh                    # about 50 minutes on one RTX 3060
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
| `scripts/analysis.py` | analysis and figures |
| `results/*.csv` | numbers behind every figure and table |

## Author

Tariq Ali, Computational Materials Science Lab, School of Materials Science and Engineering,
Kookmin University, Seoul.
