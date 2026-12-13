"""Exploratory labels on already recorded acquired calculus and D traces only; no policy, fit,
evaluation, proof, replay, removal or hypothetical execution. Not an endpoint.
Call only after the prospectively registered original ledger is complete.
"""
from pathlib import Path
import re,json,gzip,hashlib,resource,time,datetime,gc,io

def pin(raw):return hashlib.sha256(raw).hexdigest()
def syntax(key):
    work=[(key[1],key[0])];linear=[];local=key[0]
    for _ in range(local):linear.append("L")
    while work:
        z,d=work.pop()
        if type(z)is int:
            assert 0<=z<d
            linear.append(d-z-1)
        elif z[0]=="L":
            linear.extend(["L"]*z[1]);work.append((z[2],d+z[1]))
        else:
            assert len(z)==2 and z[0]!="D"
            linear.append("A");work.extend(((z[1],d),(z[0],d)))
    return linear

def contains(whole,part):
    # Prefix syntax with token boundaries. A closed part matches a subtree
    # exactly at its own binder depth; open symbols are never matched as free.
    return [i for i,q in enumerate(whole)if q==part[0]and whole[i:i+len(part)]==part]

def read(body,wanted):
    # Keep no entire checkpoint. Exact fields from the canonical source stream.
    # These are flatly named top-level fields of the nested native state.
    remain={('"'+name+'":').encode():name for name in wanted}
    areas={};tail=b"";capturing=None;buffer=bytearray()
    with gzip.GzipFile(fileobj=io.BytesIO(body))as handle:
        while remain:
            block=handle.read(262144)
            if not block:raise ValueError("missing inherited field")
            pending=tail+block;tail=b""
            while remain and pending:
                if capturing is None:
                    locations=[(pending.find(k),k)for k in remain if k in pending]
                    if not locations:
                        tail=pending[-48:];break
                    i,capturing=min(locations)
                    pending=pending[i+len(capturing):]
                buffer.extend(pending)
                if len(buffer)>32*1024**2:raise ValueError("field guard")
                text=buffer.decode("ascii")
                try:value,stop=json.JSONDecoder().raw_decode(text)
                except json.JSONDecodeError:break
                assert isinstance(value,dict if remain[capturing]=='step_times' else list)
                areas[remain.pop(capturing)]=value
                pending=bytes(buffer[stop:]);capturing=None
                buffer.clear();del text
    return areas

def code_fragments(body,needed):
    # Read literal instruction arrays only. A complete canonical list per
    # operator is accepted; its exact SHA must have been logged by report.
    wanted=set(needed);got={};tail=b""
    start=b'"code":['
    with gzip.GzipFile(fileobj=io.BytesIO(body))as handle:
        while wanted:
            block=handle.read(262144);allbytes=tail+block
            cut=max(0,len(allbytes)-8192)if block else len(allbytes)
            pos=0
            while wanted:
                n=allbytes.find(start,pos)
                if n<0 or n>=cut:break
                pos=n+len(start)
                prefix=allbytes[pos-1:pos+8191].decode("ascii")
                try:code,end=json.JSONDecoder().raw_decode(prefix)
                except (json.JSONDecodeError,RecursionError):continue
                h=pin(prefix[:end].encode("ascii"))
                if h not in wanted:continue
                assert json.dumps(code,separators=(",",":"),ensure_ascii=True).encode()==allbytes[pos-1:pos-1+end]
                wanted.remove(h);got[h]=code
            if not block:break
            tail=allbytes[cut:]
    return got,sorted(wanted)

def literal_cuts(body,ts):
    # Scan direct observed summaries. Only a small recorded table at each cut
    # is parsed and released. Neither program nor guard is evaluated.
    touched={}
    def ops(tree):
        tag=tree[0]
        return {tag} | (set().union(*(ops(z) for z in tree[1:])) if tag in ("l","a") else set())
    for t in ts:
        key=('"period":%d,"previous_cut":%d,"procedures":'%(t,t-4)).encode()
        tail=b"";started=False;used=bytearray();item=None
        with gzip.GzipFile(fileobj=io.BytesIO(body))as h:
            while True:
                b=h.read(262144)
                if not b:break
                if not started:
                    p=tail+b
                    k=p.find(key)
                    if k<0:
                        tail=p[-len(key):];continue
                    b=p[k+len(key):];started=True
                used.extend(b)
                if len(used)>32*1024**2:raise ValueError("cut size guard")
                if b',"through":'not in used[-(262144+64):]:continue
                try:item,stop=json.JSONDecoder().raw_decode(used.decode("ascii"))
                except json.JSONDecodeError:continue
                break
        if not item:raise ValueError("cut not found")
        keep={}
        for addr,s in item.items():
            m=s["learner"]
            if m and {"s","a"}.issubset(ops(m["code"])):
                keep[int(addr)]=(s["status"],m["pair"],len(m["support"]),s["training"])
        touched[t]=keep
        del used,item
    return touched

def inspect(row,home):
    seed=row["seed"];h=row["histories"]["D"];cohort=row["cohort"]
    loc=home/cohort/str(seed)/"D.json.gz"
    body=loc.read_bytes();sha=pin(body)
    assert sha==row["binding"]["D"]["members"][f"{seed}/D.json.gz"]
    need={p["role"][k]for p in h["paths"]for k in ("code_digest","previous_digest")if p["role"][k]}
    table,unread=code_fragments(body,need)
    view=read(body,["actions","app_cache","id_key","id_pair","period_logs","step_times"])
    first=row["source"]["period"]
    tables=literal_cuts(body,range(first+4,row["terminal"]["D"]["period"]+1,4))
    del body
    bank=view["id_key"];rows=view["app_cache"];pairs=view["id_pair"]
    assert len(bank)==len(pairs)
    offsets=row["steps"]["D"]
    logs=view["period_logs"]
    p0=row["source"]["period"];p1=row["terminal"]["D"]["period"]
    ends={k["period"]:k for k in logs if p0<=k["period"]<=p1}
    assert set(ends)==set(range(p0,p1+1))
    cap=lambda z:z["period_target_cap"]-z["total_allocs_cum"]
    n=ends[p1]["total_allocs_cum"]-ends[p0]["total_allocs_cum"]
    assert n==row["resource"]["D"]["exec_allocs"]+row["resource"]["D"]["theory_allocs"]
    cost=dict(initial_gap=cap(ends[p0]),terminal_gap=cap(ends[p1]),allocated=n,smallest_gap=min(map(cap,ends.values())))
    periods=view["step_times"];assert set(map(int,periods))==set(range(p0+1,p1+1))
    cost.update(recorded_steps=periods,step_cpu_review=sum(r[0] for t,r in periods.items() if int(t)%4==0),step_cpu_off_review=sum(r[0] for t,r in periods.items() if int(t)%4))
    def when(j):
        return next((int(t)for t,(lo,hi,_,_)in offsets.items()if lo<=j<hi),None)
    def first_row(eid):
        return next((r for r,e in enumerate(rows)if e[2]==eid),None)
    from collections import Counter,defaultdict
    actions=set(view["actions"]);assert len(view["actions"]) in(38,39)and 0 in actions and 1 in actions
    grouped=defaultdict(Counter);labels=[]
    one_step={}
    for j,(f,x,o)in enumerate(rows):
        if o is not None and f in actions and x in actions:one_step.setdefault(o,j)
    for cut,measures in tables.items():
        lo=offsets[str(cut)][1]
        if cut==p1:
            grouped["terminal"]["changed"]=sum(k in ("PROPOSE","REVISE")for k,*_ in measures.values())
            continue
        hi=offsets[str(cut+4)][1]
        used=defaultdict(list);operand=defaultdict(list);rehit=defaultdict(list)
        for i in range(lo,hi):
            f,x,o=rows[i]
            used[f].append(i);operand[x].append(i)
            if o is not None:rehit[o].append(i)
        for f,(status,pieces,n,train)in sorted(measures.items()):
            assert status in ("PROPOSE","REVISE","MAINTAIN") and max(pieces)<lo
            fresh=status!="MAINTAIN"
            named=f in actions
            easy=one_step.get(f,lo)<lo
            outcome=[j for j in used[f] if rows[j][2] is not None]
            dest=grouped["changed"if fresh else "same"]
            dest.update(events=1,named=int(named),short=int(named or easy),
                called=int(bool(used[f])),answered=int(bool(outcome)),
                called_rows=len(used[f]),answers=len(outcome),
                produced=int(bool(rehit[f])),operand=int(bool(operand[f])),
                called_short=int(bool(used[f]) and (named or easy)),
                called_named=int(bool(used[f]) and named))
            if fresh:labels.append(dict(cut=cut,status=status,head=f,named=named,
                paid_pair=None if not easy else one_step[f],induction=pieces,support=n,training=train,
                observed=used[f],as_input=operand[f],as_output=rehit[f]))
    freq=row["counts"]
    assert len(labels)+grouped["terminal"]["changed"]==freq.get("candidate_PROPOSE",0)+freq.get("candidate_REVISE",0)
    assert grouped["terminal"]["changed"]==freq.get("candidate_ends_window",0)
    census=dict(definition="read-only: changed vs maintained selector/application head-review; named handles or one earlier measured handle pair; any new physical rows within immediately next four periods (including non-D-attributed calls and missing values); not an opportunity, model application, omission or gain test",totals=dict(grouped),labels=labels)
    cases=[]
    for p in h["paths"]:
        z=p["role"];f,x=p["head"],p["arg"]
        chosen=p["observation"]
        item=dict(alias=p["chosen"],head=f,argument=x,procedure=z["code_digest"],previous=z["previous_digest"],
            period=p["t"],receipt=p["proposal"],first_head_row=first_row(f),first_argument_row=first_row(x),
            pair=[[i,when(i),*rows[i]]for i in z["pair"]],head_size=len(syntax(bank[f])),operand_size=len(syntax(bank[x])),
            head_definition=pairs[f],opening=p["opening"],constructed=p["constructed"])
        if p["constructed"]:
            pair,y,j=chosen[:3]
            assert rows[j]==[f,x,y]and pairs[y]==pair==[f,x] and when(j)==p["t"]
            inner=syntax(bank[x]);outer=syntax(bank[y])
            children=[[i,when(i),a,b,r]for i,(a,b,r)in enumerate(rows)if i>j and r is not None and y in (a,b)]
            item.update(evidence=chosen[:3],operand_inside=contains(outer,inner),
                head_inside=contains(outer,syntax(bank[f])),output_size=len(outer),next_count=len(children),
                later_count=sum(u[1]>p["t"]for u in children),first_uses=children[:3],
                pair_used_as_operands=[prior for prior in z["pair"]if rows[prior][2] in (f,x)])
        cases.append(item)
    return dict(seed=seed,input_sha256=sha,cases=cases,code_as_logged=table,unread_code_keys=unread,allocation=cost,census=census)
def main():
    start=time.process_time();t0=time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS,(329*1024**2,329*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(65,67))
    home=Path(__file__).resolve().parents[3]/"fkc113-machine"
    full=(Path(__file__).resolve().parent.parent/"results"/"confirmatory_verification.json").read_bytes()
    doc=json.loads(full);assert doc["complete"]and not doc["reproduced"]
    out=[]
    for line in doc["lineages"]:
        out.append(inspect(line,home));gc.collect()
    print(json.dumps(dict(scope="EXPLORATORY_ONLY: literal earlier program bytes, positional witnesses and new recorded rows, not execution, proof, necessity, causal efficacy or replacement",
        source_sha256=pin(full),cases=out,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu_s=time.process_time()-start,wall_s=time.monotonic()-t0,
        UTC=datetime.datetime.now(datetime.timezone.utc).isoformat()),sort_keys=True,separators=(",",":")))
if __name__=="__main__":main()
