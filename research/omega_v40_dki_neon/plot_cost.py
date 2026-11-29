"""Generate prediction error versus experience and cumulative Core CPU."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p = argparse.ArgumentParser()
    p.add_argument("curves", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    with a.curves.open(encoding="utf8") as f:
        data = list(csv.DictReader(f))
    fig, grid = plt.subplots(2, 2, figsize=(10.5, 7.5), constrained_layout=True)
    specs = [
        ("linear", ("separate", "small"), ["info", "dki", "disagree", "selective"], "Separated linear directions"),
        ("dynamics", ("delayed",), ["learned_info", "learned_dki", "direct_source", "random_info"], "Delayed nonlinear dynamics"),
    ]
    colors = ("#164fa2", "#aa2348", "#14764c", "#7046a8")
    labels = {"info": "Info", "dki": "DKI", "disagree": "Disagreement", "selective": "Selective DKI",
              "learned_info": "Learned + Info", "learned_dki": "Learned + DKI",
              "direct_source": "Source-covariance direct", "random_info": "Random features + Info"}
    for row, (track, worlds, arms, title) in enumerate(specs):
        for arm, color in zip(arms, colors):
            chunks = []
            for world in worlds:
                chunks.append([[float(r["observations"]), float(r["mean_mse"]), float(r["mean_core_ns"]) / 1e6]
                               for r in data if (r["track"], r["world"], r["arm"]) == (track, world, arm)])
            path = np.mean(chunks, axis=0)
            for col, x in enumerate((0, 2)):
                grid[row, col].plot(path[:, x], path[:, 1], color=color, label=labels[arm], linewidth=1.8)
        for col in range(2):
            ax = grid[row, col]
            ax.set_title(title, fontsize=11, loc="left")
            ax.set_xlabel(("Target observations", "Target Core CPU (ms)")[col])
            ax.set_ylabel("Mean evaluation MSE")
            ax.set_yscale("log")
            ax.grid(alpha=.22, linewidth=.5)
            ax.legend(fontsize=8, frameon=False)
    fig.savefig(a.output, dpi=190)


if __name__ == "__main__":
    main()
