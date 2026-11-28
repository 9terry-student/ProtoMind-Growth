"""Render observed cumulative resources and independent intervention effects."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

p=Path(__file__).resolve().parents[1]
d=json.loads((p/"reports/summary_csi.json").read_bytes())
fig, ax=plt.subplots(1,3,figsize=(13,4.3),layout="constrained")
q=d["linear"]["True"]["arms"]
pal={"Direct":"#667282","BKU_SVD":"#a22d65","CovEB":"#157d74","MultiTask":"#ce721b"}
for a,c in pal.items():
    ys=q[a]["cumulative_exposure"]
    start=0 if a=="Direct" else 480
    ax[0].plot(range(49),[start]+ys,color=c,label=a,linewidth=1.9)
ax[0].set(xlabel="New tasks attempted",ylabel="Consumed observations",title="Shared source and actual stopping")
ax[0].legend(frameon=False,fontsize=8)

worlds=("linear","nonlinear","dynamic","partial","independent","alias","null")
raw=[d["lives"][w]["arms"]["Recursive"]["lives_with_structure"]/12 for w in worlds]
guard=[d["guard"][w]["arms"]["Guard"]["accepted"]/8 for w in worlds]
ax[1].barh([i-.18 for i in range(7)],raw,height=.33,color="#a22d65",label="Original DEV")
ax[1].barh([i+.18 for i in range(7)],guard,height=.33,color="#157d74",label="Matched-df guard DEV")
ax[1].set(yticks=range(7),yticklabels=worlds,xlim=(0,1.07),xlabel="Fraction of roots",title="Anonymous structure acceptance")
ax[1].invert_yaxis()
ax[1].legend(frameon=False,fontsize=8,loc="upper center",bbox_to_anchor=(.5,-.22),ncol=2)

iq=d["inquiry"]["Switch"]
arms=("Inquiry","Random","Fixed","Disagreement")
q=[iq[a]["first_query"] for a in arms]
z=[iq[a]["total_post_source"]-q[i] for i,a in enumerate(arms)]
ax[2].bar(arms,q,label="First evidence",color="#714f91")
ax[2].bar(arms,z,bottom=q,label="Adequacy and revisit",color="#337d76")
ax[2].set(ylabel="Actual post-source observations",title="Switch inquiry and revision")
ax[2].tick_params(axis="x",labelrotation=18)
ax[2].legend(frameon=False,fontsize=8)
for a in ax:
    a.spines[["right","top"]].set_visible(False)
fig.suptitle("CSI CPU development experiments",fontsize=15,weight="bold")
fig.savefig(p/"reports/CSI_RESOURCES.png",dpi=175)
