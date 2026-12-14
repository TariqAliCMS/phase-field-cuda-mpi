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

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/600841bd97b4960bd083e77d91b2b0410d3b3830/docs/figures/ripening.gif" width="90%"></p>
<p align="center"><em>Ostwald ripening on a 2048 × 2048 grid, run on 2 GPUs: 1112 precipitates coarsen to 242. Left: phase field φ (white: matrix, red: precipitate). The black band is the diffuse interface, 0 &lt; φ &lt; 1. Right: composition c, showing the diffusion field (cream: initial matrix composition, blue: solute-depleted matrix, red: precipitate). Lighter patches in the blue are solute released by dissolving small precipitates.</em></p>

## Results

### 1. Same answer on any number of MPI ranks

Running the same simulation on 1, 2 and 4 MPI ranks gives bit-for-bit identical fields
(maximum difference exactly 0), so the boundary-row exchange is exact: each GPU receives copies of its neighbours' edge rows, which it needs to compute the Laplacian at the edges of its own slab. Solute is
conserved to 5 × 10⁻¹³ over a million steps.

### 2. Supersaturation controls the growth rate

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/600841bd97b4960bd083e77d91b2b0410d3b3830/docs/figures/growth_movie.gif" width="100%"></p>
<p align="center"><em>One precipitate growing in matrices of supersaturation c₀ = 0.1 to 0.5, all at the same time.
Top: phase field φ. The black band is the diffuse interface. Bottom: composition c; the blue ring around each precipitate is the diffusion field, the region of matrix that has lost solute to the growing precipitate.</em></p>

<p align="center">
<img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/600841bd97b4960bd083e77d91b2b0410d3b3830/docs/figures/growth_r2.png" width="48%">
<img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/600841bd97b4960bd083e77d91b2b0410d3b3830/docs/figures/growth_rate.png" width="48%">
</p>

A single precipitate (R₀ = 6) grows in matrices with supersaturation c₀ = 0.1 to 0.5.
**R² − R₀² rises linearly in time**, the signature of diffusion-controlled growth, and the
slope increases steeply with supersaturation. The growth constant λ in R = λ√(Dt) is
compared with the exact solution for a growing cylinder:

```math
\Omega = \frac{\lambda^2}{4}\ e^{\lambda^2/4}\ E_1\left(\frac{\lambda^2}{4}\right)
```

Two symbols in this equation need explaining. Both are fixed by the model's parameters; neither is fitted.

**D: how fast solute diffuses in the matrix.**
D is not an input parameter. It follows from two inputs, A and M:

| symbol | meaning | input file | value used |
|---|---|---|---|
| A | free-energy coefficient of the matrix | `A` | 1 |
| M | solute mobility | `mobility_c` | 1 |

1. In the matrix (φ = 0), away from the interface, the free energy per unit volume is

```math
f = A\,c^2
```

2. The chemical potential is its derivative:

```math
\mu = \frac{\partial f}{\partial c} = 2A\,c
```

3. Solute moves down gradients of μ (the Cahn–Hilliard equation):

```math
\frac{\partial c}{\partial t} = \nabla\cdot\left(M\,\nabla\mu\right)
```

4. Substituting μ = 2A c gives Fick's second law:

```math
\frac{\partial c}{\partial t} = 2AM\,\nabla^2 c
\qquad\Longrightarrow\qquad
D = 2AM = 2
```

**Ω: how supersaturated the matrix is, on a scale from 0 to 1.**

```math
\Omega = \frac{c_0 - c_m}{c_p - c_m}
```

Here c₀ is the starting matrix composition, and c_m and c_p are the equilibrium compositions of
the matrix and the precipitate. In this model they are the minima of the two free-energy
parabolas, A c² and B (1 − c)², so c_m = 0 and c_p = 1. The formula then reduces to **Ω = c₀**:
a matrix with c₀ = 0.3 has Ω = 0.3.

With D = 2 and Ω = c₀, the measured and predicted λ are:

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

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/600841bd97b4960bd083e77d91b2b0410d3b3830/docs/figures/gibbs_thomson.png" width="55%"></p>

A precipitate of radius R is in equilibrium with the matrix only at the chemical
potential μ = σ/R. The interface energy σ = 0.972 is measured independently, from a
flat interface, and six precipitates of different size are relaxed to equilibrium.
The simulated μ agrees with σ/R within **0.3–2.3 %**; the largest difference is for the
smallest precipitate, whose radius is only three times the interface width.

### 4. Ostwald ripening on 2048 × 2048

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/600841bd97b4960bd083e77d91b2b0410d3b3830/docs/figures/ripening_snapshots.png" width="100%"></p>
<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/600841bd97b4960bd083e77d91b2b0410d3b3830/docs/figures/ripening_kinetics.png" width="100%"></p>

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

<p align="center"><img src="https://raw.githubusercontent.com/TariqAliCMS/phase-field-cuda-mpi/600841bd97b4960bd083e77d91b2b0410d3b3830/docs/figures/scaling.png" width="85%"></p>

Measured on RTX 3090 GPUs, one MPI rank per GPU, 5000 steps, median of three runs.

| test | grid | GPUs | time per step | speed-up / efficiency |
|---|---|---|---|---|
| strong scaling | 4096 × 4096 | 1 | 8.88 ms | 1.00 |
| strong scaling | 4096 × 4096 | 2 | 4.55 ms | **1.95× (98 %)** |
| weak scaling | 4096 × 4096 | 1 | 8.88 ms | 100 % |
| weak scaling | 8192 × 4096 | 2 | 9.23 ms | **96 %** |

Splitting the same 4096 × 4096 problem over two GPUs halves the run time to within 2.5 %.
Doubling the problem together with the number of GPUs keeps the time per step within 4 %.
Only the boundary rows, two rows of the slab per field, are exchanged between GPUs, so the
communication cost is small next to the computation. One GPU updates 1.9 × 10⁹ grid cells
per second.

## Code

The source code is not publicly available. This repository contains the results, figures and data only. Access to the code can be requested from the author.

## Author

Tariq Ali, School of Materials Science and Engineering,
Kookmin University, Seoul.
