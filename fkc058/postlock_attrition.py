"""Post-registration description of literal first descendants; never an H1 input."""
import argparse,json
from collections import Counter
from pathlib import Path

from fkc046.run import blob
from fkc047.run import load
from fkc053.verify import kpair,need
from fkc056.counterfactual import row_key
from fkc057.transfer import meaning,tools
from .intervene import ARMS,POOLS,dictionary
from .run import plan_for
from .verify import phase
from .source import operational,receipts
from fkc057.transfer import history


def cases(path,p,s,expected):
    pt=p["blocks"][0];q=str(pt);box=path/str(s)
    src,_=operational(p,s);n=src["final_checkpoint"]
    keyspace=tools(n,n["online_theory"]["teids"])
    seen=history(receipts(p,s),keyspace)|{meaning(row_key(x),keyspace)
                                            for k in POOLS for x in n["online_theory"][k]}
    m=json.loads((box/"input_receipt.json").read_bytes())
    observed={};orig={}
    for a in ARMS:
        stem=box/a/f"shared-P{pt:02d}"
        checkpoint=load(Path(str(stem)+".checkpoint.json.gz"))
        trace=load(Path(str(stem)+".trace.json.gz"))
        d=phase(checkpoint,trace,pt,seen)
        native=checkpoint["final_checkpoint"]
        ks=tools(native,native["online_theory"]["teids"])
        orig[a]=(trace,d,ks)
        observed[a]=d["all_forms"]
    out={}
    for a in ("donor","self"):
        trace,d,ks=orig[a]
        borrow={meaning(k,ks) for k in dictionary(m["pairs"],a)}
        rivals=set().union(*(observed[x] for x in ARMS if x!=a))
        groups=Counter()
        observations=[]
        cyc=trace["audit"][q]["cycle"]
        rev=trace["audit"][q]["revision"]
        targets=trace["relations"][q]["visits"]
        valid_to_revise={meaning(k,ks) for k in cyc["revision_input_keys"]}
        dormant={meaning(k,ks) for k in cyc["dormant_out_keys"]}
        for f,e in d["new"].items():
            direct=[k for k,h in zip(e["ordered_parents"],e["all_parent_forms"],strict=True) if h in borrow]
            if not direct or f in rivals|borrow:
                continue
            kind=("ACTIVE" if f in d["active"] else "DORMANT" if f in dormant else
                  "ABSENT_AFTER_REVISION" if f in valid_to_revise else "FILTERED_BEFORE_REVISION")
            groups[kind]+=1
            native=[r["action"] for r in rev["decision_log"] if meaning(kpair([r["orig_lhs"],r["orig_rhs"]]),ks)==f]
            supplement=[r["action"] for r in targets if meaning(r["target"],ks)==f]
            detail={k:v for k,v in e.items() if k!="all_parent_forms"}
            observations.append({**detail,"exact_supplied_parent":direct,"pulse_retention":kind,
                                 "native_decisions":native,"supplemental_decisions":supplement})
        # Descriptive classification is only trustworthy if it agrees with the prospective intermediate count.
        count=expected["outcomes"][a]["science"]["counts"].get("exclusive_recipient_new_intermediates",0)
        need(sum(groups.values())==count,"attribute the result without changing its scope")
        out[a]={"attrition":groups,"cases":observations}
    return {"seed":s,"registered_pulse_period":pt,"by_arm":out}


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort")
    a.add_argument("raw",type=Path);a.add_argument("verified",type=Path);a.add_argument("output",type=Path);p=a.parse_args()
    plan=plan_for(p.cohort); report=json.loads(p.verified.read_bytes())
    need(report["status"]=="PASSED" and report["complete"],"description only after verified primary result")
    data=[cases(p.raw,plan,r["seed"],r) for r in report["lineages"]]
    with p.output.open("xb") as f:f.write(blob({"DESCRIPTIVE_POSTLOCK":True,"lineages":data})+b"\n")
    print({t:dict(Counter({k:sum(r["by_arm"][t]["attrition"].get(k,0) for r in data)
                            for k in ["ACTIVE","DORMANT","ABSENT_AFTER_REVISION","FILTERED_BEFORE_REVISION"]}))
           for t in ("donor","self")},flush=True)
