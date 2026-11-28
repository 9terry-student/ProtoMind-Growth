"""Static root summaries for the research archive."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common_aci import STUDY, np

p=STUDY/"reports"
r=json.loads((p/"aciContextRep001_summary.json").read_bytes())
fig, ax=plt.subplots(1,2,figsize=(12,4.4),layout="constrained")
names=("boundary_factor","identity_factor","latent_post","cumulative")
labels=("True boundary","Identity lookup","Soft vs hard","Soft vs reinvestment")
for i,(k,c) in enumerate(zip(names,("#226458","#226458","#3b68a0","#3b68a0"))):
    v=r["registered"][k]
    lo,hi=v["ci95"]
    ax[0].errorbar(v["mean"],i,xerr=[[v["mean"]-lo],[hi-v["mean"]]],fmt="o",color=c,capsize=4)
ax[0].axvline(0,color="#666666",lw=.8)
ax[0].set_yticks(list(range(len(labels))),labels)
ax[0].invert_yaxis()
ax[0].set_xlabel("Paired MSE reduction (positive favors intervention)")
ax[0].set_title("Context interventions · 16 DEV roots")
for arm,c in zip(("Hard","Reinvest","Direct","MemoryOnly","SoftMemory"),("#7d6c55","#a34a47","#46888c","#777a9d","#226458")):
    macros=r["summary"].values()
    x=float(np.mean([m[arm]["cpu"] for m in macros]))
    y=float(np.mean([m[arm]["held"] for m in macros]))
    ax[1].scatter(x,y,c=c,s=36)
    offsets={"Hard":(0,-13),"MemoryOnly":(3,5),"Direct":(-15,7),"Reinvest":(-10,6),"SoftMemory":(5,-11)}
    ax[1].annotate(arm,(x,y),xytext=offsets[arm],textcoords="offset points",fontsize=9)
ax[1].set(xlabel="Measured process CPU seconds per life",ylabel="Intervention MSE",title="Equal-exposure resource comparison")
for side in ax:
    side.grid(alpha=.2)
    side.spines[["right","top"]].set_visible(False)
fig.savefig(p/"ACI_CONTEXT_RESOURCES.png",dpi=190)
