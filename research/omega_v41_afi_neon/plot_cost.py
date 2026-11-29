"""Static CPU and observation cost figure for the AFI research record."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("curves", type=Path)
    ap.add_argument("output", type=Path)
    a = ap.parse_args()
    with a.curves.open(encoding="utf8") as f:
        curves = list(csv.DictReader(f))
    fig, axes = plt.subplots(2, 2, figsize=(10.9,7.7), constrained_layout=True)
    arms = [("functional","Functional", "#1752a1"), ("kernel_direct","Kernel direct", "#98284a"),
            ("multitask","Multitask", "#306553"), ("blocked","Blocked", "#96711c")]
    for i, case in enumerate(("related","partial")):
        for arm, label, color in arms:
            cells = [r for r in curves if r["world"] == case and r["arm"] == arm]
            cells.sort(key=lambda r:int(r["target_steps"]))
            table = np.array([[float(r[k]) for k in ("target_steps","total_core_ns","mean_unseen_mse")] for r in cells])
            axes[i,0].plot(table[:,0],table[:,2],label=label,color=color,lw=1.8,marker="o",ms=3)
            axes[i,1].plot(table[:,1]/1e6,table[:,2],label=label,color=color,lw=1.8,marker="o",ms=3)
        for j in range(2):
            ax=axes[i,j]
            ax.set_title(("Related" if not i else "Partially shared") + " dynamics",loc="left",fontsize=11)
            ax.set_xlabel("Target observations" if not j else "Source + target Core CPU (ms)")
            ax.set_ylabel("Unseen-action-sequence NMSE")
            ax.set_yscale("log")
            ax.grid(alpha=.23)
            ax.legend(fontsize=8,frameon=False)
    fig.savefig(a.output, dpi=170)


if __name__=="__main__":
    main()
