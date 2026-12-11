import glob
import os
import sys

import numpy as np
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw
from matplotlib.colors import LinearSegmentedColormap

PHI_CMAP = LinearSegmentedColormap.from_list("wr", ["#ffffff", "#b2001e"])
C_CMAP = LinearSegmentedColormap.from_list("c", [(0, "#ffffff"), (0.5, "#fff9c4"), (0.75, "#f6b26b"), (1, "#a50026")])


BLUE = np.array([0.13, 0.40, 0.67])


def comp_rgb(c, phi, c0):
    w = np.clip(4 * np.clip(phi, 0, 1) * (1 - np.clip(phi, 0, 1)), 0, 1) ** 0.5
    return C_CMAP(centred(c, c0))[..., :3] * (1 - w[..., None]) + BLUE * w[..., None]


def centred(c, c0):
    c = np.clip(c, 0, 1)
    return np.where(c < c0, 0.5 * c / c0, 0.5 + 0.5 * (c - c0) / (1 - c0))

plt.rcParams.update({"font.size": 19, "axes.titlesize": 19, "legend.fontsize": 16,
                     "lines.linewidth": 3.0, "lines.markersize": 10, "axes.linewidth": 1.5})


def read_params(path):
    p = {}
    for line in open(path):
        k, v = line.split()
        p[k] = float(v)
    return p


def frames(run, name, max_step=None):
    files = sorted(glob.glob(f"{run}/{name}_*.dat"))
    steps = [int(os.path.basename(f).split("_")[-1][:-4]) for f in files]
    keep = [k for k, s in enumerate(steps) if max_step is None or s <= max_step]
    return [steps[k] for k in keep], [files[k] for k in keep]


def free_energy(phi, c, p):
    dx, dy = p["dx"], p["dy"]
    A, B, P = p["A"], p["B"], p["P"]
    h = np.clip(phi, 0, 1) ** 3 * (10 - 15 * np.clip(phi, 0, 1) + 6 * np.clip(phi, 0, 1) ** 2)
    f = A * c ** 2 * (1 - h) + B * (1 - c) ** 2 * h + P * phi ** 2 * (1 - phi) ** 2
    grad = lambda u: ((np.roll(u, -1, 0) - u) / dx) ** 2 + ((np.roll(u, -1, 1) - u) / dy) ** 2
    f = f + p["kappa_phi"] * grad(phi) + p["kappa_c"] * grad(c)
    return f.sum() * dx * dy


def count_particles(phi):
    lab, n = ndimage.label(phi > 0.5)
    parent = list(range(n + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in list(zip(lab[0], lab[-1])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b:
            parent[find(a)] = find(b)
    roots = {find(k) for k in range(1, n + 1)}
    return len(roots)


def mpi_identity(runs, out):
    ref = {f: np.loadtxt(f"{runs}/mpi_np1/{f}_00020000.dat") for f in ("phi", "c")}
    rows = []
    for n in (1, 2, 4):
        d = max(abs(np.loadtxt(f"{runs}/mpi_np{n}/{f}_00020000.dat") - ref[f]).max() for f in ("phi", "c"))
        t = float(open(f"{runs}/log_mpi_np{n}.txt").read().split("steps in")[1].split()[0])
        rows.append((n, d, t))
    with open(f"{out}/mpi_identity.csv", "w") as f:
        f.write("ranks,max_abs_difference_vs_1_rank,wall_time_s_20000_steps\n")
        for n, d, t in rows:
            f.write(f"{n},{d:.3e},{t:.2f}\n")
    return rows


def flat_sigma(runs):
    p = read_params(f"{runs}/inputs/flat_interface.txt")
    steps, fp = frames(f"{runs}/flat_interface", "phi", p["num_steps"])
    _, fc = frames(f"{runs}/flat_interface", "c", p["num_steps"])
    phi, c = np.loadtxt(fp[-1]), np.loadtxt(fc[-1])
    Ly = p["ny"] * p["dy"]
    return free_energy(phi, c, p) / (2 * Ly), phi[:, 0], c[:, 0], p


def gibbs_thomson(runs):
    res = []
    for inp in sorted(glob.glob(f"{runs}/inputs/gibbs_thomson_R*.txt")):
        name = os.path.basename(inp)[:-4]
        p = read_params(inp)
        _, fp = frames(f"{runs}/{name}", "phi")
        _, fc = frames(f"{runs}/{name}", "c")
        phi, c = np.loadtxt(fp[-1]), np.loadtxt(fc[-1])
        prev = np.loadtxt(fp[-2])
        R = np.sqrt(phi.sum() * p["dx"] * p["dy"] / np.pi)
        R_prev = np.sqrt(prev.sum() * p["dx"] * p["dy"] / np.pi)
        n = phi.shape[0]
        c_out = np.mean([c[0, 0], c[0, n // 2], c[n // 2, 0]])
        c_in = c[n // 2, n // 2]
        res.append((p["c_matrix"], R, 2 * p["A"] * c_out, 2 * p["B"] * (c_in - 1), abs(R - R_prev) / R))
    return res


def fig_gibbs_thomson(gt, sigma, out):
    R = np.array([r[1] for r in gt])
    mu = np.array([r[2] for r in gt])
    fig, ax = plt.subplots(figsize=(7.5, 6))
    x = np.linspace(0, 1.05 * (1 / R).max(), 50)
    ax.plot(x, sigma * x, "-", color="#1f3b57", label=fr"theory $\mu=\sigma/R$, $\sigma$ = {sigma:.3f}")
    ax.plot(1 / R, mu, "o", color="#c0392b", mfc="white", mew=2.5, label="simulation")
    ax.set_xlabel("1 / R")
    ax.set_ylabel(r"chemical potential $\mu$")
    ax.set_xlim(0, x[-1]); ax.set_ylim(0, None)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out}/gibbs_thomson.png", dpi=150)
    plt.close(fig)


def label_strip(width, height, size, gap):
    fig = plt.figure(figsize=(width / 100, height / 100), dpi=100)
    fig.text(0.5, 1 - 0.5 * size / height, "phase field φ", rotation=90, ha="center", va="center",
             fontsize=15, fontweight="bold")
    fig.text(0.5, 1 - (1.5 * size + gap) / height, "composition c", rotation=90, ha="center",
             va="center", fontsize=15, fontweight="bold")
    fig.canvas.draw()
    img = Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy())
    plt.close(fig)
    return img


def ripening(runs, out_fig, out_res):
    p = read_params(f"{runs}/inputs/ripening.txt")
    steps, fp = frames(f"{runs}/ripening", "phi", p["num_steps"])
    _, fc = frames(f"{runs}/ripening", "c", p["num_steps"])
    t, F, N, Rm = [], [], [], []
    for s, a, b in zip(steps, fp, fc):
        phi, c = np.loadtxt(a), np.loadtxt(b)
        n = count_particles(phi)
        t.append(s * p["dt"]); F.append(free_energy(phi, c, p)); N.append(n)
        Rm.append(np.sqrt(phi.sum() * p["dx"] * p["dy"] / np.pi / max(n, 1)))
    t, F, N, Rm = map(np.array, (t, F, N, Rm))
    stats = np.loadtxt(f"{runs}/ripening/stats.txt")
    stats = stats[stats[:, 0] <= p["num_steps"]]
    drift = abs(stats[:, 2] - stats[0, 2]).max() / stats[0, 2]
    with open(f"{out_res}/ripening.csv", "w") as f:
        f.write("time,free_energy,particles,mean_radius\n")
        for row in zip(t, F, N, Rm):
            f.write("%.4f,%.10e,%d,%.6f\n" % row)

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.8))
    ax[0].plot(t, N, "-", color="#c0392b", lw=3.5)
    ax[0].set_xlabel("time"); ax[0].set_ylabel("number of precipitates")
    ax[1].plot(t, F, "-", color="#1f3b57", lw=3.5)
    ax[1].set_xlabel("time"); ax[1].set_ylabel("total free energy")
    ax[1].set_yscale("log")
    for a, lab in zip(ax, "ab"):
        a.text(-0.2, 1.02, f"({lab})", transform=a.transAxes, fontsize=22, fontweight="bold")
    fig.tight_layout()
    fig.savefig(f"{out_fig}/ripening_kinetics.png", dpi=150)
    plt.close(fig)

    pick = [0, len(steps) // 10, len(steps) // 3, len(steps) - 1]
    fig, ax = plt.subplots(2, 4, figsize=(16, 8.6))
    for j, k in enumerate(pick):
        ax[0, j].imshow(np.loadtxt(fp[k]).T, origin="lower", cmap=PHI_CMAP, vmin=0, vmax=1)
        ax[1, j].imshow(comp_rgb(np.loadtxt(fc[k]).T, np.loadtxt(fp[k]).T, p["c_matrix"]), origin="lower")
        ax[0, j].set_title(f"t = {t[k]:.0f}")
        for a in ax[:, j]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("phase field φ")
    ax[1, 0].set_ylabel("composition c")
    fig.tight_layout()
    fig.savefig(f"{out_fig}/ripening_snapshots.png", dpi=110)
    plt.close(fig)

    size, gap, left = 400, 8, 40
    side = label_strip(left, 2 * size + gap, size, gap)
    imgs = []
    for k in range(len(steps)):
        canvas = Image.new("RGB", (left + size, 2 * size + gap), "white")
        ph, cc = np.loadtxt(fp[k]).T[::-1], np.loadtxt(fc[k]).T[::-1]
        for row, rgb in enumerate((PHI_CMAP(np.clip(ph, 0, 1))[:, :, :3], comp_rgb(cc, ph, p["c_matrix"]))):
            tile = Image.fromarray((rgb * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
            canvas.paste(tile, (left, row * (size + gap)))
        ImageDraw.Draw(canvas).rectangle([left, 0, left + size - 1, size - 1], outline=(170, 170, 170))
        canvas.paste(side, (0, 0))
        imgs.append(canvas)
    pal = imgs[len(imgs) // 2].quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE)
    q = [im.quantize(palette=pal, dither=Image.NONE) for im in imgs]
    q[0].save(f"{out_fig}/ripening.gif", save_all=True, append_images=q[1:] + [q[-1]] * 8,
              duration=80, loop=0, optimize=False)
    return t, F, N, Rm, drift


def growth_theory(omega):
    from scipy.special import exp1
    from scipy.optimize import brentq
    g = lambda l: (l * l / 4) * np.exp(l * l / 4) * exp1(l * l / 4) - omega
    return brentq(g, 1e-3, 20)


def growth(runs, out_fig, out_res, sigma):
    rows, curves = [], []
    for inp in sorted(glob.glob(f"{runs}/inputs/growth_c*.txt")):
        name = os.path.basename(inp)[:-4]
        p = read_params(inp)
        st = np.loadtxt(f"{runs}/{name}/stats.txt")
        st = st[st[:, 0] <= p["num_steps"]]
        L2 = p["nx"] * p["dx"] * p["ny"] * p["dy"]
        steps, t, R = st[:, 0], st[:, 1], np.sqrt(st[:, 3] * L2 / np.pi)
        D = 2 * p["A"] * p["mobility_c"]
        late = t >= t[-1] / 3
        slope = np.polyfit(t[late], R[late] ** 2, 1)[0]
        c0 = p["c_matrix"]
        R_fit = R[late].mean()
        lam_sim = np.sqrt(slope / D)
        lam_flat = growth_theory(c0)
        lam_curv = growth_theory(c0 - sigma / (2 * R_fit))
        rows.append((c0, lam_sim, lam_flat, lam_curv, R_fit, slope))
        curves.append((c0, steps, R))
    with open(f"{out_res}/growth_rate.csv", "w") as f:
        f.write("supersaturation,lambda_simulation,lambda_theory_flat,lambda_theory_with_curvature,"
                "mean_radius_in_fit,dR2_dt\n")
        for o, ls, lf, lc, rf, sl in rows:
            f.write(f"{o},{ls:.5f},{lf:.5f},{lc:.5f},{rf:.3f},{sl:.5f}\n")

    colors = plt.get_cmap("plasma")(np.linspace(0.05, 0.8, len(curves)))
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for (o, st, R), col in zip(curves[::-1], colors[::-1]):
        ax.plot(st / 1e5, R ** 2 - R[0] ** 2, "-", color=col, label=f"c$_0$ = {o:.1f}")
    ax.set_xlabel(r"time steps ($\times 10^5$)")
    ax.set_ylabel(r"R$^2$ $-$ R$_0^2$")
    ax.set_xlim(0, None); ax.set_ylim(0, None)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_fig}/growth_r2.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 6))
    om = np.linspace(0.05, 0.55, 100)
    ax.plot(om, [growth_theory(o) for o in om], "-", color="#1f3b57", label="theory")
    ax.plot([r[0] for r in rows], [r[1] for r in rows], "o", color="#c0392b", mfc="white", mew=2.5,
            ms=13, label="simulation")
    ax.set_xlabel(r"supersaturation c$_0$"); ax.set_ylabel(r"growth constant $\lambda$")
    ax.set_xlim(0, 0.55); ax.set_ylim(0, None)
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out_fig}/growth_rate.png", dpi=150)
    plt.close(fig)
    return rows


def growth_movie(runs, out_fig, half_width=45.0):
    cases = []
    for inp in sorted(glob.glob(f"{runs}/inputs/growth_c*.txt")):
        name = os.path.basename(inp)[:-4]
        p = read_params(inp)
        steps, fc = frames(f"{runs}/{name}", "c")
        _, fp = frames(f"{runs}/{name}", "phi")
        cases.append((p, dict(zip(steps, fc)), dict(zip(steps, fp))))
    if not cases or len(cases[0][1]) < 3:
        return
    common = sorted(set.intersection(*[set(c[1]) for c in cases]))
    p0 = cases[0][0]
    n = int(round(half_width / p0["dx"]))
    lo, hi = int(p0["nx"]) // 2 - n, int(p0["nx"]) // 2 + n
    ext = [-half_width, half_width, -half_width, half_width]
    imgs = []
    for st in common:
        fig, ax = plt.subplots(2, len(cases), figsize=(3.0 * len(cases) + 0.6, 7.0))
        for j, (p, frc, frp) in enumerate(cases):
            ax[0, j].imshow(np.loadtxt(frp[st])[lo:hi, lo:hi].T, origin="lower", cmap=PHI_CMAP,
                            vmin=0, vmax=1, extent=ext)
            ax[1, j].imshow(comp_rgb(np.loadtxt(frc[st])[lo:hi, lo:hi].T, np.loadtxt(frp[st])[lo:hi, lo:hi].T,
                                     p["c_matrix"]), origin="lower", extent=ext)
            ax[0, j].set_title(f"c$_0$ = {p['c_matrix']:.1f}", fontsize=27)
            for a in ax[:, j]:
                a.set_xticks([]); a.set_yticks([])
        ax[0, 0].set_ylabel("φ", fontsize=27)
        ax[1, 0].set_ylabel("c", fontsize=27)
        fig.suptitle(f"time steps = {st:,}", fontsize=25, y=0.045)
        fig.subplots_adjust(left=0.06, right=0.99, top=0.92, bottom=0.09, wspace=0.05, hspace=0.05)
        fig.canvas.draw()
        imgs.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3].copy()))
        plt.close(fig)
    pal = imgs[-1].quantize(colors=256, method=Image.MEDIANCUT, dither=Image.NONE)
    q = [im.quantize(palette=pal, dither=Image.NONE) for im in imgs]
    q[0].save(f"{out_fig}/growth_movie.gif", save_all=True, append_images=q[1:] + [q[-1]] * 10,
              duration=120, loop=0, optimize=False)


if __name__ == "__main__":
    runs, repo = sys.argv[1], sys.argv[2]
    figs, res = f"{repo}/docs/figures", f"{repo}/results"
    os.makedirs(figs, exist_ok=True); os.makedirs(res, exist_ok=True)

    for n, d, tt in mpi_identity(runs, res):
        print(f"MPI {n} rank(s): max diff vs 1 rank {d:.1e}, 20000 steps in {tt:.2f} s")

    sigma, phi1d, c1d, pf = flat_sigma(runs)
    print(f"flat interface: sigma = {sigma:.5f}")
    gt = gibbs_thomson(runs)
    with open(f"{res}/gibbs_thomson.csv", "w") as f:
        f.write("c_matrix_initial,radius,mu_from_matrix,mu_from_precipitate,mu_theory_sigma_over_R,relative_change_last_interval\n")
        for cm, R, mo, mi, ch in gt:
            f.write(f"{cm},{R:.5f},{mo:.6f},{mi:.6f},{sigma / R:.6f},{ch:.1e}\n")
            print(f"c0={cm:.2f} R={R:7.3f} mu(matrix)={mo:.5f} mu(ppt)={mi:.5f} sigma/R={sigma / R:.5f} "
                  f"err={100 * (mo - sigma / R) / (sigma / R):+.1f}%  dR/R last={ch:.1e}")
    fig_gibbs_thomson(gt, sigma, figs)

    if glob.glob(f"{runs}/growth_c*/stats.txt"):
        growth_movie(runs, figs)
        for o, ls, lf, lc, rf, sl in growth(runs, figs, res, sigma):
            print(f"growth c0={o:.1f}: lambda sim {ls:.4f}  flat {lf:.4f} ({100 * (ls - lf) / lf:+.1f} %)  "
                  f"curvature {lc:.4f} ({100 * (ls - lc) / lc:+.1f} %)  R_fit {rf:.1f}")

    t, F, N, Rm, drift = ripening(runs, figs, res)
    dF = np.diff(F)
    print(f"ripening: {N[0]} -> {N[-1]} precipitates, mean R {Rm[0]:.2f} -> {Rm[-1]:.2f}")
    print(f"free energy monotone: {np.all(dF <= 1e-9 * abs(F[0]))}  ({F[0]:.4f} -> {F[-1]:.4f})")
    print(f"solute drift (relative, whole run): {drift:.1e}")
