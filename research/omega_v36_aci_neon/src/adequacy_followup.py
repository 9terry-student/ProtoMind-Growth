"""Look for reversal after early success under the same bounded poor-risk null."""
import json
import math

from common_aci import SPEC, STUDY, dump, np, paired, sha
from core_aci import ridge
from run_inquiry import World, basis, predict, RISK_LIMIT, ACTIONS

CONTRACT=STUDY/"ADEQUACY_FOLLOWUP_CONTRACT.json"


def episode(family, root):
    world=World("sustained" if family=="stationary" else family,root)
    if family=="stationary":
        world.changes=[]
    previous=0.
    inputs, outcomes, actions=[], [], []
    for t in range(world.n):
        index=min(4,int(world.selector[t]*5))
        s=world.observe(t,previous)
        outcomes.append(world.step(t,s,index))
        inputs.append(basis(s,ACTIONS)[index])
        actions.append(index)
        previous=ACTIONS[index]
    x,y=np.array(inputs),np.array(outcomes)
    beta=ridge(x[:80],y[:80],.25)
    squared=(predict(beta,x)-y)**2/4
    out={}
    for method in ("Persistent","Scheduled"):
        cycles=1
        down=up=0.
        positive=False
        found=None
        series=[]
        for t in range(80,len(y)):
            if method=="Scheduled" and t>80 and (t-80)%32==0:
                cycles+=1
                up=0.
            z=squared[t]-RISK_LIMIT
            up+=math.log1p(16*z)
            down+=math.log1p(-.95*z)
            threshold=math.log((2 if method=="Persistent" else 1)*cycles*(cycles+1)/.05)
            series.append([t,up,down,threshold,cycles])
            if up>=threshold:
                found=t
                break
            if method=="Persistent" and not positive and down>=threshold:
                positive=True
                cycles+=1
                up=0.
        out[method]={"first":found,"positive_before_end":positive,"trace":series}
    return {"family":family,"root":root,"changes":world.changes,"frozen_beta":beta.tolist(),
            "actions":actions,"features":x.tolist(),"outcomes":y.tolist(),"monitors":out}


if __name__=="__main__":
    spec=json.loads(CONTRACT.read_bytes())
    start,stop=spec["roots"]
    assert (start,stop)==(112701,112716)
    assert all(not (start<=b and stop>=a) for a,b in [*SPEC["inherited_sealed"],SPEC["roots"]["sealed"]])
    out=STUDY/"runs"/spec["id"]
    out.mkdir(exist_ok=False)
    files=[CONTRACT,*sorted((STUDY/"src").glob("*.py"))]
    dump(out/"provenance.json",{"sha256":{p.name:sha(p) for p in files},"numpy":np.__version__,"device":"cpu","roots":[start,stop]})
    effects={}
    false={}
    counts={}
    for f in spec["families"]:
        counts[f]={m:0 for m in ("Persistent","Scheduled")}
        for r in range(start,stop+1):
            row=episode(f,r)
            dump(out/f"{f}__{r}.json",row)
            change=row["changes"][0] if row["changes"] else None
            good=lambda t: t is not None and (change is None or change<=t<change+96)
            a,b=(good(row["monitors"][m]["first"]) for m in ("Persistent","Scheduled"))
            counts[f]["Persistent"]+=a
            counts[f]["Scheduled"]+=b
            if f=="sustained":
                effects[r]=int(b)-int(a)
            if change is None:
                false.setdefault(r,[]).append(int(b)-int(a))
    result={"counts":counts,"sustained_effect":paired(effects),
            "false_difference":paired({k:float(np.mean(v)) for k,v in false.items()})}
    dump(out/"completion.json",{"lives":(stop-start+1)*len(spec["families"]),"errors":[]})
    dump(STUDY/"reports"/f"{spec['id']}_summary.json", result)
    print(counts,flush=True)
