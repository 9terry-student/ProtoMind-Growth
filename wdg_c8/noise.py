
"""Matched observation-budget diagnostic of prospective decision error under clustered noise."""
import argparse
from hashlib import sha256
import json
from math import comb
from pathlib import Path

import numpy as np
from wdg01a.common import check,encode
from wdg_c8.run import HERE,read

ROOTS={kind:[1000027376401+1000*j+13*i for i in range(64)] for j,kind in enumerate(("null","persistent","rare"))}


def tail(k,n):
    return sum(comb(n,i) for i in range(k,n+1))/2**n


def trace(seed,kind):
    r=np.random.default_rng(seed)
    eps=r.normal(0,.24,(8,4))
    initial=r.normal(0,.24/(1-.92**2)**.5,8)
    outputs={}
    effect=np.zeros((8,4))
    if kind=="persistent":effect[:]=.52
    if kind=="rare":effect[::2,:]=.52
    for layout in ("adjacent","episode"):
        prev=initial[0]
        mat=[]
        for j in range(8):
            if layout=="episode":
                prev=initial[j]
            row=[]
            for i in range(4):
                prev=.92*prev+eps[j,i]
                row.append(prev+effect[j,i])
            mat.append(row)
        y=np.asarray(mat)
        for statistic in ("point","block"):
            x=y.ravel() if statistic=="point" else y.mean(axis=1)
            p=tail(int((x>0).sum()),len(x))
            outputs[layout+"_"+statistic]={"p_value":p,"gain":float(y.mean()),
                                         "approved":bool(p<=.025 and y.mean()>=.15),"observations":mat}
    return outputs


def main():
    p=argparse.ArgumentParser();p.add_argument("output",type=Path);a=p.parse_args()
    check(read(HERE/"frozen_supplement.json")["code"]["noise.py"]==sha256(Path(__file__).read_bytes()).hexdigest(),
          "noise precommit drift")
    result={k:{str(root):trace(root,k) for root in roots} for k,roots in ROOTS.items()}
    report={k:{arm:sum(v[arm]["approved"] for v in data.values()) for arm in next(iter(data.values()))}
            for k,data in result.items()}
    with a.output.open("xb") as out:
        out.write(encode({"counts":report,"observations_per_arm":32,"roots":ROOTS,"raw":result})+b"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
