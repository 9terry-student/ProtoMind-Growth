"""Post-halt custody and accounting, not another assessor.
Run only after completing every remaining untouched registered operation.
The locked group function must reject the actual records. Do not compute a
new group decision at another denominator or alter any mandatory test.
"""
from datetime import datetime,timezone
from time import process_time,perf_counter
import io,resource,sys,json,os
from zipfile import ZipFile
from collections import Counter
from pathlib import Path
from fkc046.run import blob
from fkc102 import capacity,pack,retention as R
from fkc102.archive import put_atomic
from fkc102.escrow import require as need,oid
from fkc102.source import ARMS,plan_for
from fkc102.collect import collect_decisions
from fkc102.resource_appendix import detail,aggregate
from fkc102.retention import HOME,PROJECT
LOCK="680aa76d9fd94906a65e3265f652f6f581f60abe"
K=("access","residual","objection","steer","formation","use");C="confirmatory"
S=92101
def exceptional(s,kind):
    return s==S and kind=="proof"
def readback(path,r,kind,s):
    arms=("J",)if exceptional(s,kind)else ARMS
    data=R.physical(path);j=R.journal();field={k:r[k]for k in ("bytes","sha256")}
    need(j.inspect(j.ref(path.name))==oid(data) and r["name"]==path.name and
         r["cohort"]==C and r["seeds"]==[s] and pack.card(data)==field,"changed receipt")
    raw=pack.restore(data,field,kind,C,s,arms)
    need(pack.card(raw)==r["logical_zip"],"not original ZIP")
    with ZipFile(io.BytesIO(raw))as z:
        names=pack.names(kind,C,s,arms)
        need(z.namelist()==names and {k:pack.hashof(z.read(k))for k in names}==r["members"],"wrong member")
        if kind=="proof":
            report=z.read(names[0]);zz=json.loads(report)
            need(report==blob(zz)+b"\n" and z.read(names[1])==blob(zz["binding"])+b"\n","unbound paired report")
            need(set(zz["replay_binding"])==set(arms),"absent pair misrepresented")
            for a in arms:
                sq=zz["replay_binding"][a];stem=f"confirmatory-replay/{s}/{a}"
                need(sq["summary"]==r["members"][stem+".json"]and sq["chronology"]==r["members"][stem+".trace.json.gz"],"misbound recovery")
            if exceptional(s,kind):
                need(zz["status"]==zz["locked_status"]==r["locked_status"]=="INCOMPLETE"and r["arms"]==zz["arms"]==["J"]
                   and zz["missing_arms"]==r["missing_arms"]==["W","M"]and not zz["coupled_assessment"]and
                   "outcome"not in zz and len(names)==4,"invalid partial envelope")
                for a in ("W","M"):
                    slot=zz["failures"][a]
                    need(slot["redacted"]==pack.card((PROJECT/"exceptions"/slot["name"]).read_bytes()),"stop evidence drift")
                need(zz["diagnostic"]==pack.card((PROJECT/"exceptions"/"published-notes-92101.json").read_bytes()),"note inspection drift")
            else:need(zz["status"]=="PASSED"and len(names)==8 and set(zz["outcome"]["votes"])==set(K),"lost verified report")
            return zz

def build():
    tic=perf_counter()
    need(R.parent()==LOCK and R.journal().inspect("HEAD")==LOCK,"wrong lock")
    capacity.check(HOME);p=plan_for(C)
    need(p["minimum"]==2 and set(p["arms"])==set(ARMS),"design")
    origin={};reports=[];seals=[]
    for s,kind,file,card in R.pairs():
        q=readback(file.parent/card["name"],card,kind,s)
        if kind=="raw":origin[s]=card;continue
        need(q["seed"]==s and q["cohort"]==C and q["binding"]==origin[s] and q["anchor_sha"]==p["source_sha256"][str(s)],"different origin")
        need((HOME/"confirmatory-reports"/f"{s}.json").read_bytes()==blob(q)+b"\n","changed external report")
        seals.append({**origin[s],"proof_receipt":card,"proof":card["name"],"proof_sha256":card["sha256"],"proof_size":card["bytes"]})
        reports.append(q)
    passed=[q for q in reports if q["status"]=="PASSED"]
    need([q["seed"]for q in reports]==p["seeds"]and [q["seed"]for q in reports if q not in passed]==[S]and len(passed)==5,"do not infer unverified status")
    try:collect_decisions(p,reports)
    except ValueError as e:
        need(str(e)=="missing or duplicate history","unexpected locked collector response")
        stop=str(e)
    else:raise ValueError("locked gate did not stop")
    jobs=[detail(x)for x in sorted((HOME/"logs").glob(C+"-*"))]
    stats=aggregate(jobs)
    need(stats["total_units"]==29 and stats["complete"]==29 and stats["successes"]==27 and
      set(stats["fault_or_incomplete"])=={"confirmatory-replay-92101-W","confirmatory-replay-92101-M"},"not all unaffected work closed")
    # These are copies of original local flags only; no alternative aggregate grading code.
    local={key:[x["seed"]for x in passed if x["outcome"]["votes"][key]] for key in K}
    descriptive={"formal_reports":[r["seed"]for r in passed],"local_flags":local,
        "scope":"Local observations from available individually checked histories only. No replacement cohort, group decision or imputation."}
    for field in ("metrics","selected","screen","work"):
        tally={}
        for arm in ARMS:
            counter=Counter()
            for r in passed:counter.update(r["outcome"]["details"][arm][field])
            tally[arm]=dict(counter)
        descriptive[field]=tally
    result={"cohort":C,"complete":False,"status":"INCOMPLETE","promotion":False,"lineages":reports,
            "locked_collector_rejection":stop,"cause":"92101/W and M mandatory inquiry reconstructions stopped; no coupled assessment.",
            "decisions":{x:"INCOMPLETE" for x in K},"thresholds":{x:p["minimum"] for x in K},
            "denominator":len(reports),"descriptive_only":descriptive}
    primary_fields=("cpu_s","period_cpu_s","wall_s","extra_allocations","extra_steps","extra_rows",
        "extra_bank","restores","checkpoint_bytes","inquiry_bytes")
    resources={"scope":"All 18 original terminal identities, including unverified W/M for 92101. Actor accounting includes these; never use their endpoints as verified. Successful reconstruction times below exclude the two halted attempts; full stopped costs in measured job ledger.",
        "native_verified_boundaries":[x["terminal"]["W"]for x in passed],"research_witness":"W",
        "all_verified_boundaries":[x["terminal"]for x in passed],
        "all_original_boundaries":[x["terminal"]for x in reports],
        "reconstruction_only":{str(S):{"J":reports[0]["terminal"]["J"]}},
        "excluded_from_verified":[{"seed":S,"arm":m}for m in "WM"],
        "raw_bytes":sum(x["bytes"]for x in seals),"reproof_bytes":sum(x["proof_size"]for x in seals),
        "logical_raw_bytes":sum(x["logical_zip"]["bytes"]for x in seals),
        "logical_reproof_bytes":sum(x["proof_receipt"]["logical_zip"]["bytes"]for x in seals),
        "arm_totals":{a:{**{k:sum(r["cost"][a][k]for r in reports)for k in primary_fields},
            "complete_replays":sum(a in r["replay_binding"]for r in reports),
            **{k:sum(r["cost"][a][k]for r in reports if a in r["replay_binding"])for k in ("replay_cpu_s","replay_wall_s")}}for a in ARMS},
        "peak_agent_kib":max(r["cost"][a]["peak_kib"]for r in reports for a in ARMS),
        "peak_replay_kib":max(r["cost"][a]["replay_kib"]for r in reports for a in r["replay_binding"]),
        "assessment_cpu_s":sum(r["assessment"]["cpu_s"]for r in passed),
        "custody_audit":{"cpu_s":process_time(),"peak_kib":resource.getrusage(0).ru_maxrss,
                         "wall_s":perf_counter()-tic,"utc":datetime.now(timezone.utc).isoformat()}}
    for name,entry in (("archive_receipts",seals),("resource_and_scope",resources),("verification",result)):
        put_atomic(PROJECT/"results"/("confirmatory_"+name+".json"),blob(entry)+b"\n")
    print("NO GROUP VERDICT",result["decisions"],descriptive["local_flags"],resources["custody_audit"],capacity.check(HOME))
if __name__=="__main__":
    resource.setrlimit(resource.RLIMIT_AS,(1000*2**20,1000*2**20));resource.setrlimit(resource.RLIMIT_CPU,(180,182))
    os.environ.update(GIT_CONFIG_COUNT="2",GIT_CONFIG_KEY_0="core.packedGitWindowSize",GIT_CONFIG_VALUE_0="8m",GIT_CONFIG_KEY_1="core.packedGitLimit",GIT_CONFIG_VALUE_1="96m")
    build()
