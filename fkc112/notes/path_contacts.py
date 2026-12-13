"""Exploratory labels on already recorded allocations and D paths only; no policy, fit,
evaluation, proof, replay, removal or hypothetical execution. Not an endpoint.
Call only after the prospectively registered original ledger is complete.
"""
from pathlib import Path
import json,gzip,hashlib,resource,time,datetime,gc,io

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
                assert isinstance(value,list)
                areas[remain.pop(capturing)]=value
                pending=bytes(buffer[stop:]);capturing=None
                buffer.clear();del text
    return areas

def inspect(row,home):
    seed=row["seed"];h=row["histories"]["D"];cohort=row["cohort"]
    paths=h["paths"]+h["illustrations"].get("reactive",[]);caps={}
    for m in ("N","H","E","D"):
        loc=home/cohort/str(seed)/(m+".json.gz")
        body=loc.read_bytes();sha=pin(body)
        assert sha==row["binding"][m]["members"][f"{seed}/{m}.json.gz"]
        fields=["period_logs"]
        if m=="D"and paths:fields.extend(["id_key","id_pair","app_cache"])
        view=read(body,fields);del body
        logs=view.pop("period_logs")
        p0=row["source"]["period"];p1=row["terminal"][m]["period"]
        end={k["period"]:k for k in logs if p0<=k["period"]<=p1}
        assert set(end)==set(range(p0,p1+1))
        limit=lambda z:z["period_target_cap"]-z["total_allocs_cum"]
        n=end[p1]["total_allocs_cum"]-end[p0]["total_allocs_cum"]
        assert n==row["resource"][m]["exec_allocs"]+row["resource"][m]["theory_allocs"]
        caps[m]=dict(member=sha,allocated=n,initial_gap=limit(end[p0]),terminal_gap=limit(end[p1]),
                    smallest_gap=min(map(limit,end.values())))
    if not paths:return dict(seed=seed,contacts=[],caps=caps)
    bank=view["id_key"];pairs=view["id_pair"];rows=view["app_cache"]
    assert len(bank)==len(pairs)
    periods=row["steps"]["D"]
    def when(j):return next(int(t)for t,(lo,hi,_,_)in periods.items()if lo<=j<hi)
    def used(key,start,period):
        # Later cache entries, not cache hits. Include both directions and
        # distinguish same-period traces from later-period physical involvement.
        hits=[]
        for j in range(start+1,len(rows)):
            f,x,y=rows[j]
            if y is None or key not in (f,x):continue
            t=when(j)
            hits.append([t,j,f,x,y,pairs[y]==[f,x],t>period])
        return hits
    out=[];seen=set()
    for s in paths:
        if s["first"][2]in seen:continue
        seen.add(s["first"][2])
        (f,x),y,i=s["first"][:3];(g,v),z,j=s["second"][:3]
        assert y==v and y!=z and i+1==j and when(i)==when(j)==s["t"]
        assert rows[i]==[f,x,y]and rows[j]==[g,y,z]
        assert pairs[y]==[f,x]and pairs[z]==[g,y]
        tree={n:syntax(bank[n])for n in (f,x,g,y,z)}
        item=dict(period=when(j),proposal=s.get("proposal"),first_seal=s["first"][-1],rows=[i,j],fxgyZ=[f,x,g,y,z],
                   strict=s.get("beyond_simple"),control_end=s.get("available"),same_draw_response=s["branch"],
                   second_step=s["response_class"],node_sizes=[len(tree[n])for n in (f,x,g,y,z)],
                   first_inside_second=contains(tree[z],tree[y]),argument_inside_first=contains(tree[y],tree[x]),
                   later_first=used(y,j,when(j)),later_end=used(z,j,when(j)))
        out.append(item)
    return dict(seed=seed,raw_D_sha256=sha,contacts=out,caps=caps)

def main():
    start=time.process_time();t0=time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS,(329*1024**2,329*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(45,47))
    home=Path(__file__).resolve().parents[3]/"fkc112-machine"
    full=(Path(__file__).resolve().parent.parent/"results"/"confirmatory_verification.json").read_bytes()
    doc=json.loads(full);assert doc["complete"]and not doc["reproduced"]
    out=[]
    for line in doc["lineages"]:
        out.append(inspect(line,home));gc.collect()
    print(json.dumps(dict(scope="EXPLORATORY_ONLY cumulative target gaps, literal subtree and later newly logged cache rows; not timing, proof, necessity or repeat frequency",
        source_sha256=pin(full),cases=out,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu_s=time.process_time()-start,wall_s=time.monotonic()-t0,
        UTC=datetime.datetime.now(datetime.timezone.utc).isoformat()),sort_keys=True,separators=(",",":")))

if __name__=="__main__":main()
