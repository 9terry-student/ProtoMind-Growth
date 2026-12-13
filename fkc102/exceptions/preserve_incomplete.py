"""Storage-only, nonvoting FKC-102 exception record. Not a scientific replay.
Use from repository root with PYTHONPATH=. and the authenticated live HOME.
The immutable records also remain locally decodable from archive members only.
"""
from pathlib import Path
from zipfile import ZipFile
from io import BytesIO
import os,json,resource,time,sys,fcntl,gzip
from datetime import datetime,timezone
os.environ.update(GIT_CONFIG_COUNT="2",GIT_CONFIG_KEY_0="core.packedGitWindowSize",GIT_CONFIG_VALUE_0="8m",GIT_CONFIG_KEY_1="core.packedGitLimit",GIT_CONFIG_VALUE_1="96m")
resource.setrlimit(resource.RLIMIT_AS,(1000*2**20,1000*2**20))
resource.setrlimit(resource.RLIMIT_CPU,(180,182));os.nice(19)
from fkc046.run import blob
from fkc047.observe import digest
from fkc102 import archive as A,pack,capacity,retention as R
from fkc102.retention import PROJECT,HOME
from fkc102.source import plan_for,source
from fkc102.escrow import require as need
from fkc102.resource_appendix import detail
from fkc102.choice_audit import notes_before
LOCK="680aa76d9fd94906a65e3265f652f6f581f60abe"
T=time.perf_counter();S=92101;C="confirmatory";X=PROJECT/"exceptions"
PROOF="5f55ee48133e060e4fcd0f0997504dc250e9161a9fe44ee548162c244afc0129"
Q="((4,11),((4,11),(1,v0)))==((6,20),(1,v0))"
PINS={"W":"c9246e9bd23604540ed2de8e051c3a14bd46bbf61d62abed47307edb4db9dc30",
      "M":"105f141ad5a914dd8ba267c9625c4fc5e211330e1cf0303774aba1586b03d23d"}
def clock():
    return dict(utc=datetime.now(timezone.utc).isoformat(),cpu_s=time.process_time(),
        wall_s=time.perf_counter()-T,peak_kib=resource.getrusage(0).ru_maxrss,
        child_cpu_s=sum(resource.getrusage(-1)[:2]),child_peak_kib=resource.getrusage(-1).ru_maxrss)
def checkChronology(arm,d):
    x=d["state"]["inquiry"];book=notes_before(x["prior"])if "prior"in x else {}
    entries=[]
    for pg in x["pages"]:
        t=pg["period"];search=pg["search"]
        for e in search.get("resolved",[]):
            tag=e["question"]["proposal"];z=e["result"]
            if tag==Q:
                if z["kind"]=="EXPLAIN":
                    need(tag not in book and digest(z["proof"])==PROOF,"earlier note or different proof")
                elif z["kind"]=="REUSE":
                    a,b,proof=book[tag]
                    need([a,b,digest(proof)]==z["note"]and a<t,"unbacked reuse")
                entries.append(dict(period=t,index=e["index"],event=e,release=digest(pg)))
            if z["kind"]=="EXPLAIN":book[tag]=(t,e["index"],z["proof"])
    if arm in "WM":
        p=x["pages"];need(len(p)==8 and [r["period"]for r in p]==list(range(177,185)),"period cut")
        need(all(v["search"]["planning"]["selected"]and not v["search"]["resolved"]for v in p[:3])
             and not p[3]["search"]["planning"]["selected"],"not a plan replacement")
        q=entries[0]
        need(q["period"]==180 and q["index"]==8 and q["event"]["result"]["answer"]==4599,"first publish")
        if arm=="W":
            mismatch=json.loads((X/"where-W.json").read_bytes())
            need(mismatch["plans_equal"]and mismatch["period"]==180 and mismatch["divergent_fields"]==3
              and mismatch["frozen"]==pack.card(pack.canon({k:p[3][k]for k in ("plans","search")}))
              and mismatch["member"]==PARENT["members"][f"{S}/W.json.gz"]
              and mismatch["official_stop"]["sha256"]==PINS[arm],"wrong failure cut")
    else:
        need([(e["period"],e["index"],e["event"]["result"]["kind"])for e in entries[:3]]
          ==[(178,6,"EXPLAIN"),(179,7,"REUSE"),(180,9,"REUSE")],"different J comparison")
    return entries
def starts():
    records={}
    for a,key in PINS.items():
        name=f"confirmatory-replay-92101-{a}"
        x=HOME/"logs"/name;z=detail(x)
        clean=X/(name+".txt")
        need(z["log_sha256"]==key and z["close"]["exit"]==z["tree"]["exit"]==1 and
            b"ValueError: inquiry reconstruction disagreed\n"in clean.read_bytes(),"changed halt")
        records[a]=dict(raw_hash=key,raw_bytes=z["log_bytes"],redacted=pack.card(clean.read_bytes()),name=clean.name,
                        cost=z["close"],absent=[a+".json",a+".trace.json.gz"])
    return records
if __name__=="__main__":
    need(R.parent()==LOCK,"different lock")
    capacity.check(HOME)
    prior=HOME/"confirmatory-pack/92101.json";PARENT=json.loads(prior.read_bytes())
    need(PARENT["sha256"]=="77c5e9e3b213d5c91a5c8c2b9dc80eb7ab1bbe009935fb39e7394f6226935997","wrong original")
    evidence={"stops":starts(),"observations":{}}
    a=HOME/"confirmatory-replay/92101";one=a/"J.json";two=a/"J.trace.json.gz"
    need(sorted(x.name for x in a.iterdir())==["J.json","J.trace.json.gz"],"no missing pairs invented")
    j=json.loads(one.read_bytes());raw=gzip.decompress(two.read_bytes())
    plan=plan_for(C)
    need(j["arm"]=="J" and j["seed"]==S and j["binding"]==PARENT and
      len(raw)==j["audit_bytes"]and digest(json.loads(raw))==j["audit_sha"]and
      sorted(map(int,j["checks"]))==plan["blocks"],"lost J reconstruction")
    del raw
    old,h,start=source(plan,S)
    need(j["source"]==start and j["anchor_sha"]==h,"incorrect source")
    cost={};ends={}
    for m in "WMJ":
        d,seal=A.read(plan,HOME,S,focus=m);z=d[m];w=z["state"];q=z["ticks"]["184"]
        need(z["seed"]==S and z["arm"]==m and seal==PARENT and z["original"]==start and
             z["end"]==184 and z["latest"]==q["full"] and (m!="J" or j["final"]==z["latest"]),"unbound end")
        ends[m]=dict(seed=S,period=184,state_digest=z["latest"],formation_head=w["joint_review"]["tip"],
                     notebook_head=w["inquiry"]["tip"])
        evidence["observations"][m]=checkChronology(m,z)
        cost[m]={**z["resource"],"extra_allocations":w["exec_allocs"]-old["exec_allocs"],
            "extra_steps":w["total_steps"]-old["total_steps"],"extra_rows":len(w["app_cache"])-len(old["app_cache"]),
            "extra_bank":len(w["id_key"])-len(old["id_key"]),"restores":len(z["restores"]),
            "checkpoint_bytes":q["bytes"],"inquiry_bytes":q["inquiry_bytes"]}
        if m=="J":cost[m].update(replay_cpu_s=j["CPU_s"],replay_wall_s=j["wall_s"],replay_kib=j["peak_kib"])
        del z,d,w
    need(evidence["observations"]["W"][0]["event"]==evidence["observations"]["M"][0]["event"],"note differs")
    evidence.update(label="Published-note inspection only. Independent W audit cutoff; M cut inferred, not replayed.",
        never_emitted_replay_pairs=["W","M"],prior=LOCK,diagnostic=pack.card((X/"where-W.json").read_bytes()),cost=clock())
    print("CHRONOLOGY",[(a,len(e))for a,e in evidence["observations"].items()],clock(),flush=True)

    # Four genuine members only. Not a coupled assessment and never a voting report.
    at=X/"published-notes-92101.json"
    A.put_atomic(at,pack.canon(evidence))
    receipt=HOME/"FKC-102_confirmatory_92101_reproof.json";target=receipt.with_suffix(".zip")
    report=HOME/"confirmatory-reports/92101.json";order=pack.names("proof",C,S,"J")
    report_object=dict(status="INCOMPLETE",locked_status="INCOMPLETE",seed=S,cohort=C,binding=PARENT,
        anchor_sha=h,origin=start,terminal=ends,cost=cost,missing_arms=["W","M"],arms=["J"],
        replays={"W":"INCOMPLETE","M":"INCOMPLETE","J":"RECONSTRUCTED"},
        replay_binding={"J":{"summary":pack.hashof(one.read_bytes()),"chronology":pack.hashof(two.read_bytes())}},
        diagnostic=pack.card(at.read_bytes()),failures=evidence["stops"],coupled_assessment=False,
        interpretation="Raw terminal fields include unverified W/M original states. J-only replay passed. No lineage vote.")
    docs=dict(zip(order,[blob(report_object)+b"\n",prior.read_bytes(),one.read_bytes(),two.read_bytes()],strict=True))
    need(not report.exists()and not receipt.exists()and not target.exists(),"no replacement")
    raw=pack.zipbytes(list(docs.items()),"proof");enc=pack.encode(raw,"proof",C,S,"J")
    r=dict(name=target.name,seeds=[S],cohort=C,**pack.card(enc),logical_zip=pack.card(raw),
        members={k:pack.hashof(b)for k,b in docs.items()},arms=["J"],missing_arms=["W","M"],locked_status="INCOMPLETE")
    with (HOME/"allocation.guard").open("a")as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        capacity.check(HOME,len(enc));R.protect(HOME,target,enc);capacity.check(HOME)
        out=pack.restore(R.physical(target),pack.card(enc),"proof",C,S,"J")
        need(out==raw,"changed exception ZIP")
        with ZipFile(BytesIO(out))as z:
            need(z.namelist()==order and all(z.read(k)==b for k,b in docs.items()),"wrong exceptional member")
        A.put_atomic(report,docs[order[0]])
        A.put_atomic(receipt,blob(r)+b"\n")
    A.put_atomic(X/"partial-seal-cost.json",pack.canon(clock()))
    print("SEALED_J_ONLY",r,clock(),capacity.check(HOME),flush=True)
