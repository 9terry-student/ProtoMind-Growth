"""Post-ballot descriptions of already written D and earliest offers.
No call to any policy, fit, interpreter or unobserved alternative.
The active menu and the pair of *available* calculations are not identified
by the count of training-admissible candidate programs.
"""
from pathlib import Path
from hashlib import sha256,file_digest
from collections import Counter
import gzip,json,resource,time

proof=Path("fkc117/results/confirmatory_verification.json")
base=Path("../fkc117-machine/confirmatory")

def pages(f):
    # Isolate the current inquiry pages, before the archived predecessor.
    marker=b'"scheme":"pure-sk/law-calculation/1"'
    after=b'],"prior":{"header":'
    start=stop=-1;buf=bytearray()
    with gzip.open(f,"rb") as g:
        for block in range(192):
            new=g.read(1<<20)
            if not new:break
            buf.extend(new)
            q=buf.find(marker)
            if q<0:continue
            i=buf.find(b'"pages":[',q)
            if i<0:continue
            j=buf.find(after,i)
            if j<0:continue
            start=i+len(b'"pages":[');stop=j
            break
        else:raise ValueError("inquiry prefix cap")
    assert 0<start<stop<len(buf)
    # Individual signed pages, never earlier trajectories or full state.
    del buf[stop:];del buf[:start]
    content=buf.decode('utf8');del buf
    p=0;reader=json.JSONDecoder()
    for t in range(333,345):
        m,p=reader.raw_decode(content,p)
        if t!=344:
            assert content[p]==","
            p+=1
        else:assert p==len(content)
        assert m["period"]==t and m["cut"]==(t-1)//4*4
        yield m

def inspect(seed):
    root=base/str(seed);f=root/"D.json.gz"
    with f.open("rb")as src:h=file_digest(src,"sha256").hexdigest()
    assert json.loads((root/"D.seal").read_bytes())==dict(bytes=f.stat().st_size,sha256=h)
    totals=Counter();heads=Counter();trace={}
    for page in pages(f):
        t=page["period"]
        for o in page["offers"]:
            q=o["pre"]
            if q["sampled"]!="weighted":continue
            d,_,e=q["scores"]
            totals["logged_draws"]+=1
            totals["first_priority_set_difference"]+=int(d[0]!=e[0])
            totals["second_priority_set_difference"]+=int(d[1]!=e[1])
            totals["different_draw"]+=int(q["views"][0]!=q["views"][2])
            if t>336:
                n,amb=trace.get(str(q["f"]),(0,0))
                heads["weighted_ticket"]+=1
                heads["mult_on_picked_head"]+=int(n>=2)
                heads["mult_and_set_difference"]+=int(n>=2 and d[0]!=e[0])
                heads["mult_and_draw_difference"]+=int(n>=2 and q["views"][0]!=q["views"][2])
        for v in page["decisions"]:
            q=v["pre"];d,e=q["d"][0],q["e"][0]
            state="BOTH_SILENT" if not(d or e)else "D_ONLY" if not e else "EARLY_ONLY" if not d else "AGREE" if d==e else "OPPOSE"
            totals[state]+=1
            if v["kind"]=="DIRECT" and v["status"]=="ANSWER" and v["answer"]==q["bank"]:
                totals[state+"_direct_birth"]+=1
            if v["status"]=="ANSWER":
                totals[state+"_answered"]+=1
                totals[state+"_d"]+=int(v["hits"][0])
                totals[state+"_e"]+=int(v["hits"][1])
            if t<=336:continue
            head=q["pair"][0]
            n,amb=trace.get(str(head),(0,0))
            heads["recorded"]+=1
            heads["one_or_more"]+=int(n>0)
            heads["multiple_admissible"]+=int(n>=2)
            heads["multiple_unopposed"]+=int(amb>=2)
            heads["multiple_and_either"]+=int(n>=2 and bool(d or e))
            heads["multiple_and_opposed"]+=int(n>=2 and state=="OPPOSE")
        if t in (336,340):
            table=page["review"]["procedures"]
            trace={f:(sum(a[5]>0 for a in w["assessed"]),sum(a[5]>0 and a[3]+a[4]==0 for a in w["assessed"]))for f,w in table.items()}
    return dict(seed=seed,sha256=h,offers_and_contacts=totals,later_head_pool=heads)
if __name__=="__main__":
    start=time.process_time()
    observed=[inspect(s)for s in (92113,92123,92131,92143,92153)]
    print(json.dumps(dict(label="POST_BALLOT_TICKET_CENSUS",voting=False,
        closed_sha256=sha256(proof.read_bytes()).hexdigest(),observed=observed,
        cpu_s=time.process_time()-start,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),sort_keys=True))
