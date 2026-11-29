"""Read-only causal diagnostic of source prior and basis restrictions in life records."""
import argparse
import json
from pathlib import Path

from runner import digest,put
from growth import features,filter_trace,fit,propose,score
from state import ridge,mse
import numpy as np


def episode(life):
    x=np.array([p["obs"] for p in life["rows"]])
    a=np.array([p["action"] for p in life["rows"]])
    y=np.array([p["value"] for p in life["rows"]])
    train=np.array([not p["validation"] for p in life["rows"]])
    axes=[(p,np.array(v)) for p,v in life["core_state"]["features"]]
    b=filter_trace(x)
    d=features(x,a,b,axes)
    zero=ridge(d[train],y[train],1.5)
    x0,a0,y0=(np.array(life["independent"][k]) for k in ("sensor","action","y"))
    b0=filter_trace(x0)
    test=(x0[80:],a0[80:],b0[80:],y0[80:])
    raw=(x[train],a[train],b[train],y[train])
    first=propose(b[train],a[train],y[train])
    base=fit(*raw,[first])
    residual=y[train]-features(*raw[:3],[first])@base
    second=propose(b[train],a[train],residual,exclude=(first[0],))
    revised=[first,second]
    refit=fit(*raw,revised)
    return {"registered":life["risk"],"without_source_center":score(*test,axes,zero),
            "refit_both_modes":score(*test,revised,refit),"factual_training_rows":int(train.sum())}


def main():
    p=argparse.ArgumentParser();p.add_argument("run",type=Path);p.add_argument("output",type=Path);a=p.parse_args()
    out={}
    for f in sorted(a.run.glob("root-*.json")):
        r=json.loads(f.read_bytes())
        out[f.stem]={k:[episode(z) for z in v["formed"]["lives"]] for k,v in r["arms"].items()}
    summary={k:{metric:float(np.mean([z[metric] for root in out.values() for z in root[k]]))
                for metric in ("registered","without_source_center","refit_both_modes","factual_training_rows")}
             for k in ("related","unrelated")}
    put(a.output,{"id":"rpiLifetimeAudit001","source_sha256":digest(a.run/"COMPLETE.json"),
                  "status":"descriptive post-hoc same-transcript; no environment invocations",
                  "summary":summary,"raw":out})


if __name__=="__main__":
    main()
