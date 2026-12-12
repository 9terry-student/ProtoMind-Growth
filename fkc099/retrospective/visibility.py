"""Post hoc exposure/ground accounting. The menu is not randomized over equally familiar items."""
from collections import Counter
import json
from fkc053.verify import need
from .anchor_trace import read,BASE

def visibility(r,evidence):
    s=r["seed"]
    doc=read(99,"confirmatory",s,"A")
    cp=doc["state"];table=cp["app_cache"];names=cp["online_theory"]["teids"]
    b=min(map(int,doc["periods"]))-1
    pages={p["period"]:p for p in cp["inquiry"]["pages"]if p["period"]>b}
    reps=dict(cp["online_endo_state"]["rep_tree"])
    stats=Counter();links=[];events=[];raw=[]
    for item in r["outcome"]["details"]["A"]["groups"]:
        t=item["period"];page=pages[t];offer=page["search"]["binding_test"]
        need(offer["proposal"]==item["literal"],"detached opportunity")
        cut=page["rows_before"]
        c=Counter(z for f,x,z in table[:cut])
        a,n,u=[v["input"] for v in offer["options"]]
        choices=[v["application"][2]for v in (a,n,u)]
        need(all(v["row"]<cut and table[v["row"]]==v["application"] for v in (a,n,u))and
             n["depth"]==u["depth"]and n["action_depth"]==u["action_depth"],"incorrect depth")
        y,z=choices[1:]
        need(y in names and z not in names,"named control")
        stats["match"]+=1
        stats["unnamed_fewer"]+=int(c[z]<c[y]);stats["unnamed_equal"]+=int(c[z]==c[y])
        raw.append(dict(t=t,ids=choices,returns=[c[v]for v in choices],
                        earlier_operands=[sum(v in (f,x)for f,x,w in table[:cut])for v in choices],strict=item["strict"]))
        if not item["strict"]:continue
        stats["strict"]+=1;stats["late_strict"]+=item["after_naming"]
        stats["strict_unnamed_fewer"]+=int(c[z]<c[y])
        siblings=item["legs"][-2:]
        if siblings[1]["status"]=="AGREEMENT":
            stats["agreeing_unnamed"]+=1
            stats["agreeing_unnamed_as_single_leaf"]+=int(type(reps.get(z))is int)
            stats["agreeing_unnamed_as_compound"]+=int(type(reps.get(z))is list)
        for leg in item["legs"]:
            i=leg["row"];k=leg["slot"]%2
            label=("named","unnamed")[k]
            need(leg["qualified"]and i>=cut and table[i][2]==leg["value"],"not a qualified leg")
            stats[label+"_legs"]+=1
            if leg["fresh_value"]:
                v=leg["value"]
                need(all(w!=v for f,x,w in table[:i]),"earlier output")
                later=[j for j in range(i+1,len(table)) if v in table[j][:2]]
                events.append(dict(period=t,role=label,row=i,fresh=v,subsequent_cache_operands=later))
                stats["fresh"]+=1;stats["later_new_input_rows"]+=len(later)
            for ex in evidence:
                positions=sorted({q[0] for q in ex["rows"]if q[4]==i})
                if not positions:continue
                stats[label+"_typed_uses"]+=1
                links.append(dict(period=t,row=i,role=label,positions=positions,proof=ex,
                                  threshold_marginal=ex["n"]-len(positions)<ex["threshold"]))
    return dict(seed=s,record_status=r["status"],totals=stats,measurements=raw,first_proof_roles=links,new_value=events)

if __name__=="__main__":
    folder=BASE/"fkc099"
    d=json.loads((folder/"results/confirmatory_verification.json").read_bytes())
    a=json.loads((folder/"retrospective/terminal.json").read_bytes())
    need(d["complete"] or d.get("records_complete"),"missing endpoint records")
    xs=[]
    for row,trail in zip(d["lineages"],a["A"]["histories"],strict=True):
        need(row["seed"]==trail["seed"],"different actor")
        xs.append(visibility(row,trail["evidence"]))
    print(json.dumps({"status":d["status"],"supplemental_totals":sum((x["totals"]for x in xs),Counter()),
                      "histories":xs},separators=(",",":"),sort_keys=True))
