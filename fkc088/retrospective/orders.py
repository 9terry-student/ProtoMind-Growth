"""What short future tests exist? Retrospective only, no mature data or future disclosure to learning."""
from pathlib import Path
from collections import Counter
from zipfile import ZipFile
from hashlib import sha256
import json,gzip
from fkc088.future import ROOT,plan_for,operational


def close(names,catalog,rows,limit):
    d={names[i]:(1,i) for i in sorted(catalog)}
    while True:
        changed=0
        for f,a,v in rows:
            if v is None or f not in d or a not in d:continue
            n=d[f][0]+d[a][0]
            if n<=limit and (v not in d or n<d[v][0]):
                d[v]=(n,(d[f][1],d[a][1]));changed+=1
        if not changed:return d


def screen(q,onset,next_cp):
    s=q["seed"];n=len(onset["id_key"]);names=onset["online_theory"]["teids"]
    earlier=onset["app_cache"];seen={(f,a) for f,a,r in earlier}
    later=next_cp["app_cache"][len(earlier):]
    seeds=[a[0] for a in q["active_sources"]];direct=[a[0] for a in q["active_sources"] if a[1]==1]
    full=close(names,seeds,earlier,128);tiny=close(names,direct,earlier,128)
    small=[i for i in full if full[i][0]==1];double=[i for i in full if full[i][0]==2]
    missing=sum((a,b) not in seen for a in small for b in double)+sum((b,a) not in seen for a in small for b in double)
    output={"seed":s,"old_eids":n,"one":len(small),"two":len(double),"missing_ordered_1_2":missing,"groups":[]}
    for lim in [3,4,5,256]:
        c=Counter();rs=set();fresh=set();iid=set();first=[]
        for j,(a,b,r) in enumerate(later,len(earlier)):
            if a not in full or b not in full or full[a][0]+full[b][0]>lim:continue
            c["total"]+=1
            if r is None:continue
            c["ok"]+=1;rs.add(r)
            if r<n:continue
            c["fresh_receipts"]+=1;fresh.add(r)
            if a in tiny and b in tiny:continue
            c["beyond_direct"]+=1;iid.add(r)
            if len(first)<2:first.append([j,a,b,r,full[a][1],full[b][1]])
        output["groups"].append(dict(limit=lim,counts=dict(c),distinct=[len(rs),len(fresh),len(iid)],first=first))
    return output


if __name__=="__main__":
    p=plan_for("pilot");res=ROOT/"results"
    old=json.loads((res/"pilot_only_grounding.json").read_bytes())
    proof=json.loads((res/"pilot_archive_receipts.json").read_bytes())
    out=[]
    for q in old:
        s=q["seed"];cp=operational(p,s)[0]["final_checkpoint"]
        archive,=(r for r in proof if [s]==r["seeds"])
        name=f"{s}/shared-P312.checkpoint.json.gz"
        with ZipFile(res/archive["name"]) as zp:buf=zp.read(name)
        assert sha256(buf).hexdigest()==archive["members"][name]
        final=json.loads(gzip.decompress(buf))["final_checkpoint"]
        item=screen(q,cp,final);out.append(item);print(item,flush=True)
    with (res/"pilot_only_orders.json").open("x") as stream:json.dump(out,stream,sort_keys=True,separators=(",",":"))
