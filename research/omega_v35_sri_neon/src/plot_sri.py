"""Equal-observation learning curves (Phase G): held intervention MSE along the life, root mean."""
import json
import sys

from common_sri import STUDY
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

COL = {"Guard": "#257de0", "SRIK": "#f47230", "Direct": "#00b894", "Reinvest": "#f2a600"}
NAME = {"Guard": "v3.4 Guard", "SRIK": "SRI bank", "Direct": "Direct", "Reinvest": "Direct + CPU reinvest"}


def main(run):
    d = json.loads((STUDY / "reports" / f"resource_{run}.json").read_bytes())
    fams = ["linear", "partial", "multi", "independent"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=False)
    for ax, fam in zip(axes, fams):
        c = d[fam]["curves"]
        ends = []
        for k in ("Guard", "SRIK", "Direct", "Reinvest"):
            y = np.array(c[k])
            # moving average over 4 evaluation points (128 observations) for readability
            ys = np.convolve(y, np.ones(4) / 4, mode="valid")
            x = np.arange(len(ys)) * 32 + 96
            ax.plot(x, ys, color=COL[k], lw=2, label=NAME[k])
            ends.append([ys[-1], k])
        lo, hi = ax.get_ylim()
        gap = (hi - lo) * .07
        ends.sort()
        for i in range(1, len(ends)):
            ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
        for yv, k in ends:
            ax.annotate(NAME[k], (x[-1], yv), xytext=(6, 0), textcoords="offset points", fontsize=7, color="#333333", va="center")
        ax.set_title(f"{fam} (16 roots)", fontsize=10, color="#191919")
        ax.set_xlabel("observations in life", fontsize=8, color="#666666")
        ax.grid(alpha=.25, lw=.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.tick_params(labelsize=7, colors="#666666")
        ax.set_xlim(0, x[-1] * 1.28)
    axes[0].set_ylabel("held intervention MSE (4-point mean)", fontsize=8, color="#666666")
    axes[0].legend(fontsize=7, frameon=False, loc="upper right")
    fig.suptitle("Equal observations: in-life held intervention MSE (Phase G, sriScopedRep002 / sriResource001)", fontsize=10)
    fig.tight_layout()
    fig.savefig(STUDY / "reports" / "SRI_RESOURCE_CURVES.png", dpi=150)


if __name__ == "__main__":
    main(sys.argv[1])
