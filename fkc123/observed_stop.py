"""Administrative seal after the mandatory report-condition stop.

No original trajectory, report or vote is executed here. Only custody metadata,
previously successful immutable report bytes and a pointer-collision diagnostic.
"""
import resource
resource.setrlimit(resource.RLIMIT_AS,(3200*1024**2,3200*1024**2))
resource.setrlimit(resource.RLIMIT_CPU,(60,62))
import json, gzip, time
from .archive import put_atomic
from .source import ROOT, plan_for, inputs, git
from .retention import HOME, physical
from .capacity import check
from .pack import canon, card
from .resource_appendix import detail

LOCK = "5d563d90d72185a07b244ffcbfdba450fd1803c6"
ORIGINALS = "ec61d5da51721ace376af05629c32b12dbb36c5c9096f1e5d16d4fc188aa41cd"
REPORTS = {
    92113:"cc3ac241791f4f3be11c186b03919860034cd89f9466f2118088aef816a9c643",
    92123:"1fa31ccc47d0ef1d7c7260c3c2e3655f1198870d34fc6cdd8177449fde9cfc04",
    92143:"d5d252f0be03f3d48d27750c71393b8897075bb290c97f9cc9cdc6e025566fed",
    92153:"3dfaf9f90398c043aae984cdfd0e8420dbefee5686a2720b585502f870636d68"
}
BROKEN = 92131
D = "D"
C = "confirmatory"

def collision_keys(pages):
    """Stored pointers only. No forecast, outcome, control or role queried."""
    found = []
    for page in pages:
        questions = {}
        for offer in page["offers"]:
            h = offer["pre"]
            if "issue" in h:
                questions[h["ep"]] = h["issue"]
        for recorded in page["decisions"]:
            p = recorded["pre"]
            if "issue" not in p or "echo" not in p:
                continue
            q = questions.get(p["ep"])
            issue, i, *labels = p["issue"]
            question = q["seal"] if q else None
            target = (q["pre"]["options"][i] if q and type(i) is int
                      and 0 <= i < len(q["pre"]["options"]) else None)
            found.append(dict(period=page["period"], episode=p["ep"], step=p["step"],
                              question=question, logged_issue=issue,
                              rival_signature=p["echo"]["rival"][2],
                              signature_matches=issue==question,
                              equals_last_echo=issue==p["echo"]["rival"][2],
                              same_index=bool(q and i==q["selected"]),
                              same_pair=bool(target and target[1:3]==p["pair"]),
                              same_options=bool(target and target[3:]==labels)))
    return found

def stopped(p, raw, timing, log, index):
    assert timing["close"]["exit"]==1
    original=physical(log)
    assert card(original)==dict(bytes=1765,sha256="0fa9c9108e3021cc095d7b10790318685083e3a71af7c12786ffee8db797a7f2")
    assert b"line 951, in survey" in original and b"AssertionError" in original
    redacted=original.replace(str(ROOT.parent).encode(),b"<STUDY>").replace(b"../fkc123-machine",b"<WORK>")
    assert b"/workspace"not in redacted and b"/home/"not in redacted
    base=HOME/C/str(BROKEN)
    pin=json.loads(physical(base/"D.seal"))
    assert pin["bytes"]<=1<<26 and pin["sha256"]==raw["members"]["92131/D.json.gz"]
    gz=physical(base/"D.json.gz")
    assert card(gz)==pin and index["decoded"]["bytes"]<=p["maximum_body"]
    expanded=gzip.decompress(gz)
    assert card(expanded)==index["decoded"]
    z=json.loads(expanded)
    del expanded
    cp=z["state"];book=cp["inquiry"]
    origin=inputs(C)["92131"]
    assert z["seed"]==cp["config"]["seed"]==BROKEN and z["arm"]==D
    assert z["end"]==cp["completed_periods"]==p["periods"]==404
    assert z["original"]==origin["terminal"]["state_digest"]==book["header"]["anchor"]
    assert book["prior"]==origin["parent_ledger_ref"] and not z["restores"]
    tick=z["ticks"]["404"]
    assert tick["joint"]==cp["joint_review"]["tip"] and tick["notebook"]==book["tip"]
    state=dict(seed=BROKEN,period=404,state_digest=z["latest"],
               formation_head=tick["joint"],notebook_head=tick["notebook"])
    logs=cp["period_logs"][-8:]
    assert [r["period"]for r in logs]==list(range(397,405))
    start=z["periods"]["397"]
    resource_row=dict(z["resource"],reviews=len(z["ticks"]),restores=0,
                      bank_growth=tick["bank"]-start[2],physical_rows=tick["rows"]-start[0],
                      decisions=sum(len(t["decisions"])for t in book["pages"]))
    for k, key in (("steps","stack_steps"),("episodes","episodes"),("exec_allocs","exec_allocs"),("theory_allocs","theory_allocs")):
        resource_row[k]=sum(i[key+"_delta"]for i in logs)
    stop=dict(seed=BROKEN,stage="FKC-123",cohort=C,status="INCOMPLETE",
              evidence_status="ORIGINAL_ONLY_LOG_STOP",mode="CUSTODY_NOT_SCIENCE",
              original=pin,raw=raw,source=origin["terminal"],terminal={D:state},
              votes=None,readout_retried=False,scientific_report=None,rerun=False,
              reproduced=False,resource={D:resource_row},
              stop=dict(unit=timing["unit"],exit_code=1,stopped_utc=timing["close"]["utc"],
                        error="AssertionError",location="report.py:951 survey",
                        original_log=card(original),redacted_log=card(redacted)),
              nonvoting_metadata=dict(scope="Pointer fields only; no repair, rescoring, or replacement report.",
                                      coexisting_links=collision_keys(book["pages"])))
    dest=ROOT/"results/observed_stop_92131"
    put_atomic(dest/"REPORT_STOP.txt",redacted)
    put_atomic(dest/"STOP.json",canon(stop))
    print("STOP",card(canon(stop)),card(redacted),state,stop["nonvoting_metadata"],flush=True)
    return stop

def custody():
    tic=time.process_time();clock=time.perf_counter()
    assert not (ROOT/"results/confirmatory_verification.json").exists()
    assert git("rev-parse","HEAD").decode().strip()==LOCK
    p=plan_for(C);check(HOME)
    assert len(p["claims"])==8 and set(p["seeds"])==set(REPORTS)|{BROKEN}
    raw_index=physical(HOME/"confirmatory-acquisitions-92113-92123-92131-92143-92153.json")
    assert card(raw_index)==dict(bytes=3853,sha256=ORIGINALS)
    inventory=json.loads(raw_index)
    assert inventory["anchor"]==LOCK and len(inventory["entries"])==5
    reports=[];boundaries=[];clocks=[];receipts=[];partial=[]
    for s,entry in zip(p["seeds"],inventory["entries"],strict=True):
        assert entry["seed"]==s and entry["arm"]==D and entry["ordinal"]==1
        a,b=entry["files"]
        record=physical(HOME/a["name"])
        assert card(record)=={k:a[k]for k in ("bytes","sha256")}
        raw=json.loads(record);source=HOME/b["name"]
        assert raw["seeds"]==[s] and raw["cohort"]==C and raw["name"]==source.name==f"{C}_{s}_D.zip"
        assert card(physical(source))=={k:raw[k]for k in ("bytes","sha256")}=={k:b[k]for k in ("bytes","sha256")}
        assert entry["logical_zip"]==raw["logical_zip"]
        assert detail(HOME/"logs"/f"run-confirmatory-{s}.log")["close"]["exit"]==0
        target=ROOT/"results"/source.name
        check(HOME,raw["bytes"])
        if not target.exists():target.hardlink_to(source)
        assert physical(target)==physical(source)
        path=HOME/"confirmatory-reports"/f"{s}.json";log=HOME/"logs"/f"report-confirmatory-{s}.log"
        timing=detail(log)
        if s==BROKEN:
            assert not path.exists()
            u=stopped(p,raw,timing,log,entry);partial.append(u);status=u["evidence_status"]
        else:
            data=physical(path)
            assert card(data)["sha256"]==REPORTS[s] and timing["close"]["exit"]==0
            u=json.loads(data);status=u["status"]
            assert status=="ORIGINAL_LOG_CHECKED" and not u["reproduced"]
            assert u["seed"]==s and u["cohort"]==C and u["binding"][D]==raw
            assert u["history105"]==p["history105"][str(s)]
            reports.append(u)
        assert u["terminal"][D]["period"]==404 and u["terminal"][D]["seed"]==s
        boundaries.append(u["terminal"]);clocks.append(u["resource"][D])
        receipts.append({**raw,"arm":D,"ordinal":1,"evidence_status":status,"reproduced":False})
    provenance={k:p[k]for k in ("history105","history110","source_transport","history111","source_110","reports111",
                               "history112","history113","history114","history115","history116","history117",
                               "history118","history119","history120","history121","history122")}
    common=dict(cohort=C,status="INCOMPLETE",evidence_scope="ORIGINAL_RUN_ONLY",reproduced=False,**provenance)
    verdict=dict(**common,complete=False,experimental_reproduction=False,promotion=False,
                 roster=p["seeds"],denominator=5,arm_order=[D],
                 thresholds={key:p["minimum"]for key in p["claims"]},
                 decisions={key:"INCOMPLETE"for key in p["claims"]},votes={},measures=None,
                 log_checked=[r["seed"]for r in reports],lineages=reports,stopped=partial,
                 interpretation="Mandatory readout stop. No vote on any endpoint, no reduced denominator, no retry.")
    fields=("period_cpu_s","cpu_s","wall_s","physical_rows","reviews","restores","decisions","bank_growth",
            "episodes","steps","theory_allocs","exec_allocs")
    separate=dict(**common,all_original_boundaries=boundaries,original_continuations=[x[D]for x in boundaries],
                  research_witness=D,stopped_reports=[BROKEN],science_complete=False,
                  raw_bytes=sum(r["bytes"] for r in receipts),arm_totals={D:{k:sum(x[k]for x in clocks)for k in fields}},
                  scope="Five original D terminals only. Four immutable report records; no cohort tally.",
                  custody_cpu_s=time.process_time()-tic,custody_wall_s=time.perf_counter()-clock,
                  custody_peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    for suffix,doc in (("archive_receipts",receipts),("resource_and_scope",separate),("verification",verdict)):
        data=canon(doc);check(HOME,len(data))
        put_atomic(ROOT/"results"/("confirmatory_"+suffix+".json"),data)
        print(suffix,card(data))
    print(separate["arm_totals"],separate["custody_peak_kib"])

if __name__=="__main__":custody()
