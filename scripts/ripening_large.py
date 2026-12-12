import glob
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(__file__))
C_LO = 0.02
from analysis import comp_rgb, phi_rgb, read_params, free_energy, title_strip

plt.rcParams.update({"font.size": 19})


def particle_areas(phi, cell):
    lab, n = ndimage.label(phi > 0.5)
    parent = list(range(n + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a, b in list(zip(lab[0], lab[-1])) + list(zip(lab[:, 0], lab[:, -1])):
        if a and b:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb
    counts = np.bincount(lab.ravel(), minlength=n + 1)
    areas = {}
    for k in range(1, n + 1):
        r = find(k)
        areas[r] = areas.get(r, 0) + counts[k]
    return np.array(list(areas.values()), float) * cell


def lsw(u):
    g = np.zeros_like(u)
    m = u < 1.5
    v = u[m]
    g[m] = (4 / 9) * v ** 2 * (3 / (3 + v)) ** (7 / 3) * (1.5 / (1.5 - v)) ** (11 / 3) * np.exp(-v / (1.5 - v))
    return g


def load(path):
    d = np.load(path)
    return int(d["step"]), d["phi"].astype(np.float64), d["c"].astype(np.float64)


def main(packed, inp, figs, res):
    p = read_params(inp)
    files = sorted(glob.glob(os.path.join(packed, "frame_*.npz")))
    cell = p["dx"] * p["dy"]
    rows, radii = [], {}
    for f in files:
        step, phi, c = load(f)
        A = particle_areas(phi, cell)
        R = np.sqrt(A / np.pi)
        t = step * p["dt"]
        rows.append((t, len(R), R.mean(), free_energy(phi, c, p), phi.mean()))
        radii[t] = R
    rows = np.array(rows)
    t, N, Rm, F = rows[:, 0], rows[:, 1], rows[:, 2], rows[:, 3]

    with open(os.path.join(res, "ripening.csv"), "w") as fo:
        fo.write("time,particles,mean_radius,free_energy,area_fraction\n")
        for r in rows:
            fo.write("%.1f,%d,%.6f,%.10e,%.6f\n" % tuple(r))
    with open(os.path.join(res, "ripening_radii.csv"), "w") as fo:
        fo.write("time,radius\n")
        for tt, R in radii.items():
            for r in R:
                fo.write("%.1f,%.5f\n" % (tt, r))

    fit = t >= 200
    k, b = np.polyfit(t[fit], Rm[fit] ** 3, 1)
    r2 = np.corrcoef(t[fit], Rm[fit] ** 3)[0, 1] ** 2
    print(f"N {int(N[0])} -> {int(N[-1])}, <R> {Rm[0]:.2f} -> {Rm[-1]:.2f}")
    print(f"<R>^3 = {k:.4f} t + {b:.1f}  (R^2 = {r2:.4f}, t >= 200)")
    print(f"area fraction {rows[-1, 4]:.3f}")

    fig, ax = plt.subplots(1, 3, figsize=(19, 5.6))
    ax[0].plot(t, N, "o", color="#c0392b", ms=6)
    ax[0].set_yscale("log")
    ax[0].set_xlabel("time"); ax[0].set_ylabel("number of precipitates")
    ax[1].plot(t, Rm ** 3, "o", color="#c0392b", ms=6, label="simulation")
    tt = np.linspace(t[fit][0], t[-1], 50)
    ax[1].plot(tt, k * tt + b, "-", color="#1f3b57", lw=3, label=f"linear fit, R² = {r2:.4f}")
    ax[1].set_xlabel("time"); ax[1].set_ylabel("⟨R⟩³")
    ax[1].legend(frameon=False, fontsize=16, loc="upper left")
    late = [x for x in sorted(radii) if x >= 200]
    pick = late[:: max(1, len(late) // 4)][:4] + ([late[-1]] if late[-1] not in late[:: max(1, len(late) // 4)][:4] else [])
    pick = pick[-4:]
    cols = ["#fdae61", "#f46d43", "#d73027", "#a50026"]
    bins = np.linspace(0, 2.2, 17)
    for x, col in zip(pick, cols):
        R = radii[x]
        h, e = np.histogram(R / R.mean(), bins=bins, density=True)
        ax[2].plot(0.5 * (e[1:] + e[:-1]), h, "o-", color=col, lw=2, ms=6, label=f"t = {x:.0f} ({len(R)})")
    u = np.linspace(0, 1.5, 300)
    ax[2].plot(u, lsw(u), "--", color="#1f3b57", lw=3, label="LSW")
    ax[2].set_xlabel("R / ⟨R⟩"); ax[2].set_ylabel("probability density")
    ax[2].legend(frameon=False, fontsize=14, loc="upper right")
    ax[2].set_ylim(0, 2.6)
    for a, lab in zip(ax, "abc"):
        a.text(-0.2, 1.03, f"({lab})", transform=a.transAxes, fontsize=22, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "ripening_kinetics.png"), dpi=130)
    plt.close(fig)

    c0 = p["c_matrix"]
    snap_t = [t[0], t[2], t[len(t) // 4], t[-1]]
    fig, ax = plt.subplots(2, 4, figsize=(18, 9.4))
    for j, x in enumerate(snap_t):
        i = int(np.argmin(abs(t - x)))
        _, phi, c = load(files[i])
        ax[0, j].imshow(phi_rgb(phi.T), origin="lower")
        ax[1, j].imshow(comp_rgb(c.T, c0, C_LO), origin="lower")
        ax[0, j].set_title(f"t = {t[i]:.0f}  ({int(N[i])})", fontsize=20)
        for a in ax[:, j]:
            a.set_xticks([]); a.set_yticks([])
    ax[0, 0].set_ylabel("phase field φ", fontsize=20)
    ax[1, 0].set_ylabel("composition c", fontsize=20)
    fig.tight_layout()
    fig.savefig(os.path.join(figs, "ripening_snapshots.png"), dpi=110)
    plt.close(fig)

    size, gap, top, bottom = 440, 10, 44, 40
    width, height = 2 * size + gap, top + size + bottom
    head = title_strip(width, top, size, gap, 0, ["phase field φ", "composition c"])
    imgs = []
    for k, f in enumerate(files):
        _, phi, c = load(f)
        ph, cc = phi.T[::-1], c.T[::-1]
        canvas = Image.new("RGB", (width, height), "white")
        canvas.paste(head, (0, 0))
        for col, rgb in enumerate((phi_rgb(ph), comp_rgb(cc, c0, C_LO))):
            tile = Image.fromarray((rgb * 255).astype(np.uint8)).resize((size, size), Image.LANCZOS)
            canvas.paste(tile, (col * (size + gap), top))
        ImageDraw.Draw(canvas).rectangle([0, top, size - 1, top + size - 1], outline=(170, 170, 170))
        foot = title_strip(width, bottom, width, 0, 0, [f"t = {t[k]:.0f}     {int(N[k])} precipitates"])
        canvas.paste(foot, (0, top + size))
        imgs.append(canvas)
    pal = imgs[len(imgs) // 2].quantize(colors=128, method=Image.MEDIANCUT, dither=Image.NONE)
    q = [im.quantize(palette=pal, dither=Image.NONE) for im in imgs]
    q[0].save(os.path.join(figs, "ripening.gif"), save_all=True, append_images=q[1:] + [q[-1]] * 8,
              duration=140, loop=0, optimize=False)


if __name__ == "__main__":
    main(*sys.argv[1:5])
