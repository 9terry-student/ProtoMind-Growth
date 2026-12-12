"""Post-lock separate mathematical reconciliation, never a replacement for frozen verification."""
"""Registered verdict helper: original data and replay reports are both checksum-bound."""
import argparse,json,gzip,subprocess,sys
from hashlib import sha256
from resource import getrusage,RUSAGE_SELF
from time import process_time,perf_counter
from pathlib import Path
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need
from .source import ARMS,plan_for,source
from .supplemental_score import assess
from fkc054.run import checksum
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED
from .source import ROOT
from .archive import read,put_atomic,proof_zip

def coupled(p,home,s):
    start=process_time();wall=perf_counter()
    cp,h,begin=source(p,s);docs,seal=read(p,home,s)
    folder=home/(p["cohort"]+"-replay")/str(s);aud={}
    binding={}
    for arm in ARMS:
        a=folder/(arm+".json");b=folder/(arm+".trace.json.gz")
        detail=json.loads(a.read_bytes())
        raw=gzip.decompress(b.read_bytes())
        need(detail["arm"]==arm and detail["seed"]==s and detail["binding"]==seal and detail["source"]==begin
             and detail["anchor_sha"]==h and detail["audit_bytes"]==len(raw)
             and detail["audit_sha"]==digest(json.loads(raw)) and sorted(map(int,detail["checks"]))==p["blocks"],
             "missing or inconsistent prior report")
        binding[arm]={"summary":sha256(a.read_bytes()).hexdigest(),"chronology":sha256(b.read_bytes()).hexdigest()}
        aud[arm]=detail
    detail=home/"logs/score-92153"
    log=detail.read_bytes()
    name=ROOT/"results/92153_capped_assessor.txt"
    c=p["cohort"]
    need(c==p["cohort"]and c=="confirmatory" and s==92153 and
         b"EXTERNAL_CAP" in log and b"RESOURCE" in log and not (home/"confirmatory-reports/92153.json").exists(),
         "wrong exceptional lane")
    resource=json.loads(log.split(b"RESOURCE ")[-1].splitlines()[0])
    need(resource["exit"]!=0 and resource["max_rss_kib"]>0
         and name.read_bytes()==log.replace(str(ROOT.parent).encode("utf8"),b"<checkout>"),
         "no preserved exceptional assessor")
    normal=(ROOT/"score.py").read_bytes()
    new=(ROOT/"supplemental_score.py").read_bytes()
    need(new==b'"""Post-lock supplemental: consult the traversal-bounded interpreter first only in alphabet()."""\n'+
         normal.replace(b'lhs=L.norm(root);rhs=Referee(5000000).full(root)',
                        b'rhs=Referee(5000000).full(root);lhs=L.norm(root)'),
         "supplemental scope drift")
    proof=dict(sha256_source=sha256(normal).hexdigest(),sha256_supplemental=sha256(new).hexdigest(),
               first_invocation=resource,capped_attempt_sha=sha256(log).hexdigest(),
               redacted_log_sha=sha256(name.read_bytes()).hexdigest(),raw=seal,prior_replays=binding,
               scope="Only move 5,000,000-visit referee before the 6,000-contraction normalizer for the diagnostic 36-name substitutions; retain all unresolved as unknown. No new simulation. No original trial promoted. The six-history preregistered gate stays INCOMPLETE.")
    outcome=assess(p,cp,docs,aud)
    end={m:{"state_digest":z["latest"],"formation_head":z["state"]["joint_review"]["tip"],
            "notebook_head":z["state"].get("inquiry",{}).get("tip"),"seed":s,"period":p["periods"]}
         for m,z in docs.items()}
    cost={}
    for m,d in docs.items():
        w=d["state"];t=p["periods"];q=d["ticks"][str(t)]
        cost[m]={**d["resource"],"extra_allocations":w["exec_allocs"]-cp["exec_allocs"],
                 "extra_steps":w["total_steps"]-cp["total_steps"],"extra_rows":len(w["app_cache"])-len(cp["app_cache"]),
                 "extra_bank":len(w["id_key"])-len(cp["id_key"]),"restores":len(d["restores"]),
                 "checkpoint_bytes":q["bytes"],"inquiry_bytes":q["inquiry_bytes"],
                 "replay_cpu_s":aud[m]["CPU_s"],"replay_wall_s":aud[m]["wall_s"],"replay_kib":aud[m]["peak_kib"]}
    result={"seed":s,"cohort":p["cohort"],"status":"SUPPLEMENTAL_RECONCILED","locked_status":"INCOMPLETE","supplement":proof,"binding":seal,"replay_binding":binding,
            "anchor_sha":h,"origin":begin,"terminal":end,"outcome":outcome,"cost":cost,
            "assessment":{"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,
                          "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}
    path=home/(p["cohort"]+"-reports")/f"{s}.json"
    put_atomic(path,blob(result)+b"\n")
    put_atomic(ROOT/"results"/"92153_supplement.json",blob(proof)+b"\n")
    print("SUPPLEMENTAL_ONLY",s,outcome["votes"],outcome["base_state_equal_at_every_review"],result["assessment"],flush=True)
    return result

def supplement_zip(home,c,s):
    report=home/(c+"-reports")/f"{s}.json"
    out=home/f"FKC-099_{c}_{s}_reproof.zip"
    d=json.loads(report.read_bytes());seal=home/(c+"-pack")/f"{s}.json"
    need(d["status"]=="SUPPLEMENTAL_RECONCILED" and d["locked_status"]=="INCOMPLETE" and s==92153 and d["seed"]==s and d["cohort"]==c and
         d["binding"]==json.loads(seal.read_bytes()),"unverified report")
    docs={str(x.relative_to(home)):x.read_bytes() for x in (report,seal)}
    for arm in ARMS:
        for label,ext in (("summary",".json"),("chronology",".trace.json.gz")):
            f=home/(c+"-replay")/str(s)/(arm+ext);data=f.read_bytes()
            need(sha256(data).hexdigest()==d["replay_binding"][arm][label],"reconstruction drift")
            docs[str(f.relative_to(home))]=data
    if not out.exists():
        tmp=out.with_suffix(".prepared")
        with ZipFile(tmp,"w") as z:
            for k,v in docs.items():z.writestr(ZipInfo(k,date_time=(2026,12,12,0,0,0)),v,compress_type=ZIP_DEFLATED)
        tmp.replace(out)
    with ZipFile(out) as z:
        need(set(z.namelist())==set(docs) and all(z.read(k)==v for k,v in docs.items()),"proof archive mismatch")
    print(out.name,out.stat().st_size,checksum(out),flush=True)
    return out

if __name__=="__main__":
    p=plan_for("confirmatory");home=Path(sys.argv[1]);seed=92153
    if not (home/"confirmatory-reports"/"92153.json").exists():coupled(p,home,seed)
    supplement_zip(home,"confirmatory",seed)
