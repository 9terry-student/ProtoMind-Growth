"""Render standalone resource curves from the released root-paired summary."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

STUDY=Path(__file__).resolve().parents[1]


def draw(ranking=False):
    evidence=json.loads((STUDY/"reports/summary_rsl.json").read_bytes())
    data=evidence["ranking" if ranking else "replication"]
    families=(("SFK_delay_dev","Delay"),("SFK_integrator_dev","Integrator"),("RSL_hybrid_dev","Hybrid"))
    if ranking:
        families=families[:2]
    axes=("heldout_nll","cumulative_exposure","cumulative_cpu")
    names=("Pre-update NLL (nats)","Cumulative exposure","Cumulative CPU (s)")
    fig,grid=plt.subplots(len(families),3,figsize=(12,3+1.7*len(families)),layout="constrained")
    for i,(key,label) in enumerate(families):
        result=data[key] if ranking else data[key]["cumulative"]
        strongest=result["baseline"]
        main,control,profiles=("LateRank","EarlyRankMatched",result["cost"]) if ranking else ("RSL","NoComposition",result["arms"])
        for j,k in enumerate(axes):
            axis=grid[i,j]
            for arm,color,style in ((main,"#952a4b","-"),(control,"#475569","--"),(strongest,"#00736d","-")):
                points=profiles[arm]["trajectory"]
                axis.plot([p["block"]+(j>0) for p in points],[p[k] for p in points],lw=1.45,
                          label=arm,color=color,linestyle=style)
            for b in (22,44,66,88,110):
                axis.axvline(b,color="#dee2ed",lw=0.8,zorder=0)
            axis.set_xlim(0,132)
            axis.set_xticks((0,22,44,66,88,110,132))
            axis.spines[["top","right"]].set_visible(False)
            axis.tick_params(labelsize=8)
            if i==0:
                axis.set_title(names[j],loc="left",fontsize=11)
            if j==0:
                axis.set_ylabel(label)
                axis.legend(loc="upper right",fontsize=7,frameon=False)
            if j==1:
                axis.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f"{v/1000:.0f}k"))
            if i==len(families)-1:
                axis.set_xlabel("Lifetime block")
    title="RSL ranking cohort expenditure and prediction" if ranking else "RSL observed CPU DEV expenditure and prediction"
    fig.suptitle(title,fontsize=15,weight="bold")
    output="RSL_RANK_COST_CURVES.png" if ranking else "RSL_LIFETIME_CURVES.png"
    fig.savefig(STUDY/"reports"/output,dpi=175)


if __name__=="__main__":
    draw()
    draw(ranking=True)
