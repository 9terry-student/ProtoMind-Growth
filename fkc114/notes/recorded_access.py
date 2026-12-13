"""Post-closure descriptive questions about literal observed histories only.
No trials, alternative decisions, refitting, replay or proof. Not a vote.
"""
from pathlib import Path
from collections import Counter
import json,gzip,io,hashlib,time,resource,datetime,gc
def pin(data):return hashlib.sha256(data).hexdigest()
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


def pages(body):
    # Read only recorded choice masks and application events. The 114
    # header distinguishes the 16 new pages from all carried notebooks.
    marker=b'"scheme":"pure-sk/empirical-address/1"'
    with gzip.GzipFile(fileobj=io.BytesIO(body))as h:
        rest=b""
        def field(name):
            nonlocal rest
            while name not in rest:
                part=h.read(65536)
                if not part:raise ValueError(name)
                rest=rest[-len(name):]+part
            rest=rest.split(name,1)[1]
        def array(name):
            nonlocal rest
            field(name+b'[')
            rest=b'['+rest
            while True:
                if len(rest)>8388608:raise ValueError("literal width")
                try:
                    value,end=json.JSONDecoder().raw_decode(rest.decode("ascii"))
                    assert isinstance(value,list)
                    rest=rest[end:];return value
                except json.JSONDecodeError:
                    part=h.read(65536)
                    if not part:raise
                    rest+=part
        field(marker)
        for _ in range(16):
            yield array(b'"decisions":'),array(b'"offers":')

def inspect(z,home):
    s=z["seed"];arm=z["histories"]["D"];p=z["source"]["period"]
    body=(home/z["cohort"]/str(s)/"D.json.gz").read_bytes()
    assert pin(body)==z["binding"]["D"]["members"][f"{s}/D.json.gz"]
    data=read(body,["app_cache","step_times"])
    rows=data["app_cache"];times=data["step_times"];spans=z["steps"]["D"]
    old=spans[str(p+1)][2]
    summary=Counter();first={};r=0;slots=[]
    # A literal chronological route is not a formula or a computation.
    # Count only the earliest logged return carrying each ID. Index the
    # first table contact as the callable, where observed after that return.
    source={};encountered=set();earlier_counts={};taken=Counter()
    boundaries={spans[str(k)][0] for k in (p+1,p+5,p+9,p+13)}
    for j,(g,a,y) in enumerate(rows):
        if j in boundaries:earlier_counts[j]=dict(taken)
        if g not in encountered:
            encountered.add(g)
            if g>=2 and g!=a and y is not None and g in source:
                taken[source[g][1]]+=1
        if y is not None:source.setdefault(y,[j,g,a])
    origins=Counter();later=[]
    delayed={}
    for entry in arm["opportunities"]:
        if entry["lot"]!="R":continue
        for w in entry["events"]:
            if w[1][0]==entry["recent"]and w[0]>entry["k"]+1 and w[-2]and w[-1]:
                delayed[w[2]]=[w[3],entry["t"]]
    for t,(events,offers)in enumerate(pages(body),p+1):
        lo,hi,a,b=spans[str(t)]
        cut=(t-1)//4*4
        guide={(v["pre"]["ep"],v["pre"]["step"]):v["pre"]for v in offers}
        for item in arm["opportunities"]:
            if item["t"]!=t or item["lot"]=="N":continue
            k=item["k"];ep=item["ep"]
            mv=guide.get((ep,k))
            if mv:
                assert mv["cut"]==cut and mv["views"][0]==item["route"][k]
            head=item["recent"]if item["lot"]=="R"else item["peer"]
            called=[v for v in item["events"]if v[1][0]==head]
            slots.append(dict(t=t,episode=ep,head=head,width=k,assignment=item["lot"],
                            recorded=bool(mv),sampled=mv["sampled"]if mv else None,
                            eligible=mv["scores"][0][0].bit_count()if mv else None,
                            chosen_priority=bool(mv["d"][0])if mv else None,
                            immediate_application=item["route"][k+1]==0,
                            head_rows=[[v[0],v[2],v[3],v[4],v[5],v[-2],v[-1]]for v in called]))
        for m in events:
            q=m["pre"];j=q["before"];f,x=q["pair"]
            assert lo<=j<=hi and q["review"]==cut
            while r<j:
                first.setdefault(rows[r][0],r);r+=1
            summary["events"]+=1
            if m["kind"]!="DIRECT"or m["status"]!="ANSWER":continue
            for y in set((f,x)):
                if y in delayed and delayed[y][1]<t:
                    later.append([delayed[y][0],y,t,m["row"],[f,x],m["answer"],m["answer"]==q["bank"]])
            if f<2 or f==x:continue
            assert rows[m["row"]]==[f,x,m["answer"]]
            summary["direct_distinct_nonprimitive"]+=1
            if f in first:continue
            summary["never_a_table_head"]+=1
            if f>=old:summary["also_newer_head"]+=1
            if f in source and source[f][0]<j:
                i,a0,param=source[f]
                summary["known_producer"]+=1
                if earlier_counts[spans[str(cut+1)][0]].get(a0,0)>=2:
                    summary["earlier_siblings"]+=1
                    if a0>=2:summary["nonprimitive_producer"]+=1
                    if m["answer"]==q["bank"]:
                        summary["earlier_siblings_first_bank_return"]+=1
                        if a0>=2:summary["nonprimitive_producer_first_bank_return"]+=1
                        origins[a0]+=1
                        if f>=spans[str(cut+1)][2]:
                            summary["head_after_latest_cut_and_new_result_with_siblings"]+=1
            if m["answer"]==q["bank"]:
                summary["first_bank_return"]+=1
                if f>=old:summary["also_newer_head_first_bank_return"]+=1
    assert summary["events"]==arm["physical_events"]
    assert len(slots)==sum(z["counts"].get("lot_"+k,0)for k in "RC")
    return dict(seed=s,summary=summary,slots=slots,delayed_hits=sorted(delayed.items()),delayed_later=later,sha256=pin(body),producer_histogram_of_new=sorted(origins.items()),
                review_period_cpu_s=sum(v[0]for k,v in times.items()if int(k)%4==0),
                period_cpu_s=sum(v[0]for v in times.values()))

def main():
    start=time.process_time();t0=time.monotonic()
    resource.setrlimit(resource.RLIMIT_AS,(329*1024**2,329*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(65,67))
    home=Path(__file__).resolve().parents[3]/"fkc114-machine"
    full=(Path(__file__).resolve().parent.parent/"results"/"confirmatory_verification.json").read_bytes()
    doc=json.loads(full);assert doc["complete"]and not doc["reproduced"]
    out=[]
    for line in doc["lineages"]:
        out.append(inspect(line,home));gc.collect()
    print(json.dumps(dict(scope="EXPLORATORY ONLY. First live recorded table-head contacts (including prior no-results); first bank return does not exclude earlier subterms. Null priority availability is unrecorded, not zero.",
        source_sha256=pin(full),cases=out,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        cpu_s=time.process_time()-start,wall_s=time.monotonic()-t0,
        UTC=datetime.datetime.now(datetime.timezone.utc).isoformat()),sort_keys=True,separators=(",",":")))
if __name__=="__main__":main()
