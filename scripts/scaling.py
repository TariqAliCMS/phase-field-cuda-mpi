import csv
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update({"font.size": 19})


def main(csv_path, out):
    rows = list(csv.DictReader(open(csv_path)))
    strong = sorted((int(r["gpus"]), float(r["median_seconds"])) for r in rows if r["test"] == "strong")
    weak = sorted((int(r["gpus"]), float(r["median_seconds"])) for r in rows if r["test"] == "weak")
    n_s = np.array([n for n, _ in strong]); t_s = np.array([t for _, t in strong])
    n_w = np.array([n for n, _ in weak]); t_w = np.array([t for _, t in weak])
    speedup = t_s[0] / t_s
    eff_w = 100 * t_w[0] / t_w
    nmax = max(n_s.max(), n_w.max())

    fig, ax = plt.subplots(1, 2, figsize=(13, 5.4))
    x = np.arange(1, nmax + 1)
    ax[0].plot(x, x, "--", color="0.55", lw=2.5, label="ideal")
    ax[0].plot(n_s, speedup, "o-", color="#c0392b", lw=3.5, ms=12, label="measured")
    for n, s in zip(n_s, speedup):
        ax[0].annotate(f"{s:.2f}×", (n, s), textcoords="offset points", xytext=(16, -8), fontsize=17)
    ax[0].set_xticks(x); ax[0].set_xlim(0.7, nmax + 0.3); ax[0].set_ylim(0.7, nmax + 0.4)
    ax[0].set_xlabel("number of GPUs"); ax[0].set_ylabel("speed-up")
    ax[0].set_title("strong scaling, 4096 × 4096", fontsize=19)
    ax[0].legend(frameon=False, loc="upper left")

    ax[1].bar(n_w, eff_w, width=0.5, color="#1f3b57")
    for n, e in zip(n_w, eff_w):
        ax[1].text(n, e - 12, f"{e:.0f} %", ha="center", fontsize=18, color="white", fontweight="bold")
    ax[1].axhline(100, ls="--", color="0.55", lw=2.5)
    ax[1].set_xticks(x); ax[1].set_xlim(0.4, nmax + 0.6); ax[1].set_ylim(0, 118)
    ax[1].set_xlabel("number of GPUs"); ax[1].set_ylabel("parallel efficiency (%)")
    ax[1].set_title("weak scaling, 4096 × 4096 per GPU", fontsize=19)
    for a, lab in zip(ax, "ab"):
        a.text(-0.18, 1.04, f"({lab})", transform=a.transAxes, fontsize=22, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "scaling.png"), dpi=130)
    print("strong speed-up", speedup, "efficiency %", 100 * speedup / n_s)
    print("weak efficiency %", eff_w)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
