"""Descriptive original-log extracts only. No learner call, evaluator or refit.
Read a small slice of the stored syntax in the sealed actor's ordered ID bank.
"""
import json,gzip,resource,time,hashlib,sys
resource.setrlimit(resource.RLIMIT_AS,(329*1024**2,329*1024**2))
resource.setrlimit(resource.RLIMIT_CPU,(90,91))
from collections import Counter
from pathlib import Path
from fkc111.retention import HOME
from fkc111.archive import put_atomic
from fkc111.pack import canon,card

def ops(t):
    if t[0] in ("a","l"):
        return sum((ops(n) for n in t[1:]),Counter({t[0]:1}))
    return Counter({t[0]:1})

def raw_keys(path,ids,sha):
    assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
    if not ids:return {}
    token=b'"id_key":[';buf=b""
    with gzip.open(path,"rb")as f:
        while token not in buf:
            stream=f.read(65536)
            assert stream
            buf=buf[-len(token):]+stream
        text=buf.split(token,1)[1].decode("ascii")
        i=0;need=set(ids);ret={};parser=json.JSONDecoder()
        while need:
            try:key,k=parser.raw_decode(text)
            except json.JSONDecodeError:
                extra=f.read(65536)
                assert extra
                text+=extra.decode("ascii");continue
            if k>=len(text):text+=f.read(65536).decode("ascii")
            if i in need:
                assert len(key)==2
                ret[str(i)]=key;need.remove(i)
            if need:assert text[k]==","
            text=text[k+1:];i+=1
    return ret

def contact_pages(path):
    # Only the new notebook's sealed primary pages; no ancestor movement,
    # learner reconstruction, prediction computation or prior fit.
    token=b'"inquiry":{"header":';buf=b""
    with gzip.open(path,"rb")as f:
        while token not in buf:
            stream=f.read(65536);assert stream
            buf=buf[-len(token):]+stream
        text=buf.split(token,1)[1].decode("ascii")
        parser=json.JSONDecoder()
        def read_one():
            nonlocal text
            while True:
                try:obj,k=parser.raw_decode(text)
                except json.JSONDecodeError:
                    buf=f.read(262144);assert buf
                    text+=buf.decode("ascii");continue
                text=text[k:]
                if len(text)<16:text+=f.read(65536).decode("ascii")
                return obj
        head=read_one()
        assert head["mode"]=="T" and head["start"]==256 and text.startswith(',"pages":[')
        text=text[len(',"pages":['):]
        for i in range(12):
            page=read_one()
            assert page["period"]==257+i
            yield page["period"],page["decisions"]
            if i<11:
                assert text[0]==","
                text=text[1:]
            else:assert text[0]=="]"

def immediate(path,winners):
    # Did spontaneous contact place an assembled answer into a subsequent
    # direct application? What was in the actual second prediction record?
    events=[];tally=Counter()
    for period,episode in contact_pages(path):
        traces={}
        for e in episode:
            v=e["pre"];key=(v["ep"],v["step"])
            assert key not in traces;traces[key]=e
        for item in winners:
            if item["period"]!=period:continue
            tick=item["step"];ep=item["ep"];source=traces[ep,tick]
            assert item["answer"]==source["answer"]and item["row"]==source["row"]
            tally["late_step"]+=int(tick>=6)
            next_event=traces.get((ep,tick+1))
            if not next_event:continue
            prospective=next_event["pre"]
            if prospective["pair"][1]!=item["answer"]:continue
            tally["immediate_root"]+=1
            if next_event["kind"]!="DIRECT"or next_event["status"]!="ANSWER":continue
            fresh=next_event["answer"]>=prospective["bank"]
            logged=prospective["forecasts"]["learner"]is not None
            correct="learner"in next_event["exact"]
            tally["direct_real"]+=1
            tally["second_defined"]+=logged;tally["second_exact"]+=correct
            tally["second_fresh"]+=fresh;tally["second_fresh_exact"]+=fresh and correct
            tally["early_enough_upper_bound"]+=tick<=5
            if any(y["answer"]==next_event["answer"]and y["row"]==next_event["row"] for y in winners):
                tally["second_also_assembled"]+=1
            events.append([period,ep,tick,item["row"],item["answer"],next_event["row"],prospective["pair"][0],
                           next_event["answer"],fresh,logged,correct])
    return dict(events=events,tally=dict(tally))

def extract(file):
    raw=file.read_bytes();z=json.loads(raw);seed=z["seed"]
    j=z["histories"]["T"];cases=[];distribution=Counter();heads=set();programs=set()
    for point in j["decisions"]:
        f=point["pair"][0]
        m=j["rules"][str(point["review"])+":"+str(f)]
        acts=ops(m["code"]);wins=point["actual_hits"]
        heads.add(f);programs.add(canon(m["code"]))
        distribution["guarded"]+=m["guard"]is not None
        distribution["at_least_two_applications"]+=acts["a"]>=2
        distribution["at_least_two_selectors"]+=acts["s"]>=2
        distribution["same_forecast_by_early"]+="early"in wins
        distribution["same_forecast_by_ignoring_adverse"]+="unguarded"in wins
        distribution["both_simple_also_right"]+=("early"in wins and "single"in wins)
        distribution["neither_simple_right"]+=("early"not in wins and "single"not in wins)
        distribution["recent_and_same_forecast_by_old"]+=("old"in wins and point["pair_recent"])
        distribution["neither_simple_nor_unrestricted"]+=not any(n in wins for n in ("early","single","unguarded"))
        contacts=[q for q in j["actual_use"]if q["origin"]==point["row"]]
        if point["classification"]=="assembly":
            rank=[int(any(q["fresh"]for q in contacts)),int(bool(contacts)),int("corrected_old"in point),
                  int(acts["a"]>=2 and acts["s"]>=2),int(not point["prior_self_role"]),
                  int(point["pair_recent"]),int("early"not in wins),-m["n"],-point["row"]]
            cases.append((rank,point,m,contacts))
    evidence=[];selected=[]
    if cases:
        selected=[max(cases,key=lambda x:x[0])]
        simple=next((case for case in cases if "early"in case[1]["actual_hits"]and
            "single"in case[1]["actual_hits"]and case[1]["pair"][0]!=selected[0][1]["pair"][0]),None)
        if simple:selected.append(simple)
    ids=set()
    for rank,point,m,contacts in selected:
        ids.add(point["pair"][1]);ids.add(point["answer"])
        for _,_,x,y in m["seeds"]:ids.update((x,y))
        for q in contacts:ids.update((*q["pair"],q["answer"]))
        evidence.append(dict(rank=rank,point=point,procedure=m,physical_followup=contacts))
    pin=z["binding"]["members"][str(seed)+"/T.json.gz"]
    keys=raw_keys(HOME/"confirmatory"/str(seed)/"T.json.gz",ids,pin)
    immediate_use=immediate(HOME/"confirmatory"/str(seed)/"T.json.gz",[case[1] for case in cases])
    return dict(seed=seed,report=card(raw),original_member=pin,immediate=immediate_use,heads=len(heads),
                distinct_code=len(programs),descriptive_only=distribution,examples=evidence,stored_keys=keys)

def main():
    t=time.process_time();w=time.perf_counter()
    folder=HOME/"confirmatory-reports"
    files=list(sorted(folder.glob("*.json")))
    allowed={"92113","92123","92131","92143","92153"}
    actual={f.stem for f in files}
    assert "92113"not in actual and actual<allowed and actual
    assert all((Path("fkc111/results")/("observed_stop_"+i)/"STOP.json").is_file()for i in allowed-actual)
    cuts=[extract(file) for file in files]
    data=canon(dict(status="ORIGINAL_RECORD_ILLUSTRATIONS_ONLY",votes=False,experimental_reproduction=False,omitted=sorted(allowed-actual),
       immediate_fields=["period","episode","step","first_row","intermediate","second_row","second_callable","last_answer","last_new","second_forecast_defined","second_exact"],
       caution="The second forecast was made only after the first observed answer. The step-only upper bound is not evidence that both choices were legal.",
       selection="Per history, prioritize a subsequent new return then any later direct use, qualifying correction, multiple constructors and selectors, absence of the same callable as training input or answer under itself, a recent generation role, earliest-pair nonmatch, shorter and earlier; contrast with the first different head also matched by both simpler controls where available. Absolute-level native keys transcribed. No demonstration of semantic novelty or causal necessity.",
       lineages=cuts,cpu_s=time.process_time()-t,wall_s=time.perf_counter()-w,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    put_atomic(HOME/"original_illustrations.json",data)
    print(card(data),[(e["seed"],e["heads"],e["distinct_code"],len(e["examples"]))for e in cuts])
if __name__=="__main__":main()
