"""Standalone CPU DEV cost and Pareto profiles."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE=Path(__file__).resolve().parents[1]
STAT=json.loads((BASE/"reports/summary_bku.json").read_bytes())["replication"]
FAMILIES=(("SFK_delay_dev","Delay"),("SFK_integrator_dev","Integrator"),("RSL_hybrid_dev","Hybrid"))
ARMS=(("Window32","#697586","Window32"),("Window32BKU","#9e2860","BKU"),
      ("Window32Exp","#087d78","Experience reinvestment"),("Window32CPU","#cf731e","CPU reinvestment"))

fig,grid=plt.subplots(3,3,figsize=(12,8),layout="constrained")
for i,(world,name) in enumerate(FAMILIES):
    g=STAT[world]["arms"]
    for arm,color,label in ARMS:
        r=g[arm]
        curve=r["budget_trajectory"]
        grid[i,0].plot(range(len(curve)),[s["nll"] for s in curve],color=color,linewidth=1.2,label=label)
        grid[i,1].scatter(r["exposure"]/1000,r["nll"],color=color,s=40,label=label)
        grid[i,2].scatter(r["cpu"],r["nll"],color=color,s=40,label=label)
    grid[i,0].set_ylabel(name)
    grid[i,0].set_xlim(0,132)
    grid[i,0].set_xticks([0,22,44,66,88,110,132])
    for x in (22,44,66,88,110):
        grid[i,0].axvline(x,color="#e0e5ee",lw=.8,zorder=0)
    for axis in grid[i]:
        axis.spines[["right","top"]].set_visible(False)
        axis.tick_params(labelsize=8)
for j,title in enumerate(("Pre-update NLL by block","Mean NLL vs total exposure","Mean NLL vs process CPU")):
    grid[0,j].set_title(title,loc="left",fontsize=10)
for axis,label in zip(grid[-1],("Lifetime block","Unique observed transitions (thousands)","CPU seconds")):
    axis.set_xlabel(label)
grid[0,1].legend(fontsize=7,frameon=False)
fig.suptitle("BKU development cost and loss",fontsize=16,weight="bold")
fig.savefig(BASE/"reports/BKU_RESOURCE.png",dpi=175)
