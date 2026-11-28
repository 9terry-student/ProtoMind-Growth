"""Render the measured CPU/experience curves stored in the DEV report."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE=Path(__file__).resolve().parents[1]
data=np.genfromtxt(HERE/"reports"/"CPU_EXPERIENCE_CURVES.csv",delimiter=",",names=True)
fig,(left,right)=plt.subplots(1,2,figsize=(10.7,4.15),layout="constrained")
x=data["observations_before_prediction"]
for label, loss, cpu, c in (
    ("WindowDirect","window","window","#245fbb"),
    ("MDI","mdi","mdi","#9b4b19"),
    ("ACI SoftMemory","SoftMemory","SoftMemory","#23836d"),
    ("ACI Direct","Direct","Direct","#6f587a"),
):
    left.plot(x,data[f"panel_mse_{loss}"],label=label,color=c,lw=1.8)
    right.plot(x,1000*data[f"cumulative_cpu_{cpu}"],label=label,color=c,lw=1.8)
for ax in (left,right):
    ax.axvline(528,color="#475569",lw=1,ls="--")
    ax.set_xlim(464,784)
    ax.set_xlabel("Observations before prediction")
    ax.grid(alpha=.20)
left.set_title("Independent panel error")
left.set_ylabel("MSE")
left.text(534,.95,"Intervention",transform=left.get_xaxis_transform(),va="top",color="#475569",fontsize=9)
right.set_title("Mean process CPU usage")
right.set_ylabel("Cumulative CPU milliseconds")
right.legend(frameon=False,loc="upper left")
fig.suptitle("MDI replication · 384 paired factorial lives")
fig.savefig(HERE/"reports"/"MDI_CPU_EXPERIENCE.png",dpi=180,facecolor="white")
