"""Post-lock analysis of the stage that removed admitted reducing forms."""
import argparse
from pathlib import Path
from time import process_time

from fkc045 import verify as V
from fkc046.run import blob
from fkc047.run import load
from fkc049.verify import audit_groups
from fkc051.verify import parse
from .verify import raw


def deletion_witnesses(call):
    # The frozen constructor makes one round. Rebuild the reducing pool in its
    # recorded order, then use an independent full-rescan normalizer.
    start=[parse(row) for row in call["context"]["red"]]
    known=set(start)
    fresh=[parse((r["lhs"],r["rhs"])) for r in call["raw"].values() if r["tier"]=="unified_reducing"]
    order=sorted(start+fresh,key=lambda e:(V.size(e[0]),V.size(e[1]),int(e not in known),
                                          V.skey(e[0]),V.skey(e[1])))
    nf=V.NF(order,4)
    removed={}
    while True:
        for i in reversed(range(len(order))):
            if i in nf.dead:
                continue
            lhs,rhs=order[i]
            final,_,_,steps=nf.path(lhs,skip=i)
            if final!=rhs:
                continue
            removed[V.key(lhs,rhs)]=[{"premise":V.key(*order[j]),"path":list(p),"next":V.J(term)}
                                     for j,p,term in steps]
            nf.kill(i)
            break
        else:
            break
    return sorted(V.key(*e) for i,e in enumerate(order) if i not in nf.dead),removed


def diagnose(root):
    out=[]
    for f in sorted(root.glob("*/integrated.json.gz")):
        rec=load(f)
        for p,interface in rec["interface"].items():
            call=rec["calls"][p]
            cy=rec["audit"][p]["cycle"]
            target={raw(l):l for l in interface["proposal"]["candidates"].values()
                    if l["lhs_size"]>l["rhs_size"] and raw(l) in cy["expansion_input_keys"]}
            if not target:
                continue
            kept,steps=deletion_witnesses(call)
            expected=audit_groups(rec["audit"][p]["revision"],True)[0]
            out.append({"seed":rec["seed"],"period":int(p),"remaining_pool_matches":kept==expected,
                        "admitted_reducing":sorted(target),
                        "removal_witnesses":{k:steps[k] for k in sorted(target.keys()&steps.keys())}})
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    cpu=process_time()
    out=diagnose(a.folder)
    with a.out.open("xb") as f:
        f.write(blob({"cases":out,"cpu_s":process_time()-cpu})+b"\n")
    print(len(out),sum(c["remaining_pool_matches"] for c in out),
          sum(len(c["removal_witnesses"]) for c in out))


if __name__=="__main__":
    main()
