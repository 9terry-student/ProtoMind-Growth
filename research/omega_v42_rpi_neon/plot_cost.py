"""Plot scientific RPI cost and risk curves from the frozen summaries."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    p=argparse.ArgumentParser();p.add_argument("csv",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    with a.csv.open(encoding="utf8") as f:
        rows=list(csv.DictReader(f))
    fig,axs=plt.subplots(2,2,figsize=(10,7.4),constrained_layout=True)
    palette=["#2055a3","#a32956","#258173","#91691d"]
    for i,(name,case,title,arms) in enumerate((
        ("growth","needed","New memory demand",("grow","wide","unconditional","retain")),
        ("transfer","remap","Sensor remapping",("aligned","naive","afi","history_direct")))):
        for color,arm in zip(palette,arms):
            cells=[r for r in rows if (r["track"],r["world"],r["arm"]) == (name,case,arm)]
            cells.sort(key=lambda r:int(r["observation_or_snapshot"]))
            x=np.array([[float(z[q]) for q in ("observation_or_snapshot","mean_core_ns","mean_risk")] for z in cells])
            for j in range(2):
                axs[i,j].plot(x[:,j]/(1 if j==0 else 1e6),x[:,2],marker="o",lw=1.7,color=color,label=arm.replace("_"," "))
        for j in range(2):
            ax=axs[i,j]
            ax.set_title(title,loc="left")
            ax.set_xlabel("Factual observations" if j==0 else "Cumulative Core CPU (ms)" if i==0 else "Core CPU per checkpoint (ms)")
            ax.set_ylabel("Held-out NMSE")
            ax.set_yscale("log")
            ax.grid(alpha=.24)
            ax.legend(frameon=False,fontsize=8)
    fig.savefig(a.output,dpi=170)


if __name__=="__main__":
    main()
