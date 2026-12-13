"""Custody only after a mandatory readout stop, never a corrected assessment.
This cannot issue, reconstruct or repair any registered result or vote.
"""
import resource
resource.setrlimit(resource.RLIMIT_AS,(3200*1024**2,3200*1024**2))
resource.setrlimit(resource.RLIMIT_CPU,(1500,1502))
from pathlib import Path
import sys,json,hashlib,time,gzip,gc
from .source import ROOT,plan_for,input_info,git
from .retention import HOME
from .archive import put_atomic
from .capacity import check
from .pack import card,canon
from .resource_appendix import detail

def physical(folder,file,binding):
    p=folder/file
    assert not p.is_symlink()and card(p.read_bytes())==binding
    return p

def boundary(seed,plan,raw,log,location):
    before=time.process_time();clock=time.perf_counter()
    d=detail(log)
    assert d["close"] and d["close"]["exit"]!=0
    data=log.read_bytes()
    error="RecursionError: maximum recursion depth exceeded"
    assert error.encode() in data and b'in shape' in data and b'in walk' in data
    redacted=data.replace(str(ROOT.parent).encode(),b"<STUDY>").replace(b"../fkc111-machine",b"<WORK>")
    assert b"/workspace/"not in redacted and b"/home/"not in redacted
    put_atomic(location/"REPORT_STOP.txt",redacted)
    pin=json.loads((HOME/"confirmatory"/str(seed)/"T.seal").read_bytes())
    source=physical(HOME/"confirmatory"/str(seed),"T.json.gz",pin)
    assert pin["sha256"]==raw["members"][str(seed)+"/T.json.gz"]
    with gzip.open(source,"rb")as g:z=json.load(g)
    cp=z["state"]
    _,_,parent=input_info(plan,seed)
    assert z["arm"]=="T"and z["seed"]==cp["config"]["seed"]==seed
    assert z["original"]==parent["state_digest"]==cp["inquiry"]["header"]["anchor"]
    assert z["end"]==cp["completed_periods"]==plan["periods"]and not z["restores"]
    assert cp["inquiry"]["state"]==cp["joint_review"]["seal"]
    assert cp["inquiry"]["header"]["mode"]=="T"
    last=z["ticks"][str(z["end"])]
    assert last["joint"]==cp["joint_review"]["tip"] and last["notebook"]==cp["inquiry"]["tip"]
    state=dict(seed=seed,period=z["end"],state_digest=z["latest"],
               formation_head=last["joint"],notebook_head=last["notebook"])
    # Pure container depth counts. Do not call shape, restore the candidate,
    # read predictions, run the scientific report, score or fill missing cells.
    deepest=0;above=[];owner=None
    for n,k in enumerate(cp["id_key"]):
        todo=[(k,1)];high=1
        while todo:
            x,depth=todo.pop()
            if depth>high:high=depth
            for u in x:
                if type(u)is list:todo.append((u,depth+1))
        if high>=490:above.append([n,high,cp["id_period"][n]])
        if high>deepest:deepest=high;owner=n
    agent=dict(z["resource"],reviews=len(z["ticks"]),restores=0,
               bank_growth=last["bank"]-z["periods"][str(plan["boundary"]+1)][2],
               physical_rows=last["rows"]-z["periods"][str(plan["boundary"]+1)][0])
    record=dict(seed=seed,stage="FKC-111",mode="TERMINAL_AND_STORAGE_METADATA_ONLY",
                status="INCOMPLETE",evidence_status="ORIGINAL_ONLY_LOG_STOP",votes=None,
                reproduced=False,rerun=False,readout_retried=False,scientific_report=None,
                original=pin,source=parent,raw=raw,terminal={"T":state},resource={"T":agent},
                stop=dict(unit=d["unit"],error=error,original_log=card(data),redacted_log=card(redacted),
                          exit_code=d["close"]["exit"],stopped_utc=d["close"]["utc"]),
                syntax_diagnostic=dict(maximum_stored_list_nesting=deepest,first_maximum_id=owner,
                    at_least_490=[*above],legend=["identity","stored_list_levels","birth_period"],
                    note="Diagnostic only. No inference that a particular identity was the first triggering key."),
                custody_cpu_s=time.process_time()-before,custody_wall_s=time.perf_counter()-clock)
    put_atomic(location/"STOP.json",canon(record))
    print("PARTIAL",seed,record["stop"],"depth",deepest,owner,len(above),card(canon(record)))
    return record

def preserve(stops):
    tic=time.process_time();clock=time.perf_counter()
    plan=plan_for("confirmatory")
    assert set(stops)<=set(plan["seeds"]) and 92113 in stops
    assert not (ROOT/"results/confirmatory_verification.json").exists()
    reports=[];partial=[];receipts=[];boundaries=[];clocked=[]
    for seed in plan["seeds"]:
        name=str(seed);pack=HOME/"confirmatory-pack"
        raw=json.loads((pack/(name+".json")).read_bytes())
        require={k:raw[k]for k in ("bytes","sha256")}
        source=physical(pack,raw["name"],require)
        assert raw["seeds"]==[seed] and list(raw["members"])==[f"{seed}/T.json.gz"]
        check(HOME,raw["bytes"]);dest=ROOT/"results"/raw["name"]
        if not dest.exists():dest.hardlink_to(source)
        assert dest.read_bytes()==source.read_bytes()
        path=HOME/"confirmatory-reports"/(name+".json");log=HOME/"logs"/("report-confirmatory-"+name+".log")
        assert detail(HOME/"logs"/("run-confirmatory-"+name+".log"))["close"]["exit"]==0
        if seed in stops:
            assert not path.exists()
            loc=ROOT/"results"/("observed_stop_"+name)
            u=boundary(seed,plan,raw,log,loc)
            partial.append(u);status=u["evidence_status"]
            gc.collect()
        else:
            u=json.loads(path.read_bytes())
            assert u["status"]=="ORIGINAL_LOG_CHECKED"and not u["reproduced"]and u["binding"]==raw
            assert u["seed"]==seed and u["source_transport"]==plan["source_transport"][name]
            assert detail(log)["close"]["exit"]==0
            reports.append(u);status=u["status"]
        term=u["terminal"]
        assert term["T"]["period"]==plan["periods"]and term["T"]["seed"]==seed
        clocked.append(u["resource"]["T"]);boundaries.append(term)
        receipts.append({**raw,"evidence_status":status,"reproduced":False})
    verdict=dict(status="INCOMPLETE",complete=False,cohort="confirmatory",promotion=False,
        history110="INCOMPLETE",experimental_reproduction=False,reproduced=False,
        source_transport=plan["source_transport"],history105=plan["history105"],
        evidence_scope="ORIGINAL_RUN_ONLY",roster=plan["seeds"],denominator=len(plan["seeds"]),
        decisions={key:"INCOMPLETE"for key in plan["claims"]},votes={},measures=None,
        log_checked=[s["seed"]for s in reports],lineages=reports,stopped=partial,
        interpretation="No cohort endpoint can be voted. Do not recode missing science as zero or substitute a smaller cohort.")
    separate=dict(cohort="confirmatory",evidence_scope="ORIGINAL_RUN_ONLY",reproduced=False,status="INCOMPLETE",
        all_original_boundaries=boundaries,original_continuations=[x["T"]for x in boundaries],
        research_witness="T",history105=plan["history105"],history110="INCOMPLETE",
        source_transport=plan["source_transport"],stopped_reports=sorted(stops),science_complete=False,
        raw_bytes=sum(r["bytes"]for r in receipts),
        arm_totals={"T":{k:sum(row[k]for row in clocked)for k in
                 ("cpu_s","wall_s","period_cpu_s","fit_cpu_s","predict_cpu_s","reviews","restores","physical_rows","bank_growth")}},
        scope="Five original T trajectories reached terminal boundaries. Custody, not repaired science. No official tally.",
        custody_cpu_s=time.process_time()-tic,custody_wall_s=time.perf_counter()-clock,
        custody_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for suffix,doc in (("archive_receipts",receipts),("resource_and_scope",separate),("verification",verdict)):
        data=canon(doc);check(HOME,len(data))
        put_atomic(ROOT/"results"/("confirmatory_"+suffix+".json"),data)
        print(suffix,card(data))
    print("custody clocks",separate["custody_cpu_s"],separate["custody_wall_s"],separate["custody_peak_kib"])
if __name__=="__main__":preserve({int(x)for x in sys.argv[1:]})
