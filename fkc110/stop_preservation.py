"""Conditional preservation only: 92153 archive transport failed after four original seals.

No policy execution. This exception is admissible only if the frozen codec
actually refuses the final one-file envelope and no such envelope or report
exists. Do not replace the cohort report or treat this as a voting result.
"""
from pathlib import Path
import json,time,resource,gzip,gc
from .source import git, ROOT, ARMS, BRANCH, input_info, plan_for
from .retention import HOME,results
from .archive import put_atomic
from .capacity import check
from .pack import card,canon,SMALL,WIDE
from .report import inspect,survey,align
from .resource_appendix import detail

c="confirmatory";s=92153
lock="28415daf6796f4d632ba78c79b512e1b0438fc61"

def checked_bytes(path):
    assert path.is_file() and not path.is_symlink()
    return path.read_bytes()

def pinned_copy(path,target):
    data=checked_bytes(path)
    check(HOME,len(data))
    put_atomic(target,data)
    return card(data)

def preserve(home):
    tic=time.perf_counter();start=time.process_time()
    assert home.resolve()==HOME and __debug__ and git("rev-parse","HEAD").decode().strip()==lock
    assert not git("diff","--name-only",lock,"--","fkc110/registry","fkc110/operational")
    p=plan_for(c);assert p['seeds']==[92113,92123,92131,92143,s]
    _,_,origin=input_info(p,s)
    assert ARMS==("O","N","L","F")
    assert WIDE==268435456 and SMALL==67108864
    assert all(not path.exists() for path in (HOME/"confirmatory-pack/92153.json",
       HOME/"confirmatory-pack/confirmatory_92153.zip",HOME/"confirmatory-reports/92153.json"))
    log=HOME/"logs/run-confirmatory-92153.log"
    stop=detail(log);assert stop["tree"]["exit"]==1 and stop["close"]["exit"]!=0
    text=checked_bytes(log).decode("utf8")
    assert "ValueError: oversize archive" in text
    assert [r.split()[3] for r in text.splitlines()if r.startswith("SEALED ORIGINAL 92153 ") ]==list(ARMS)
    out=ROOT/"results/observation_only_92153"
    assert not out.exists()
    scope="NO_PACK_INCOMPLETE";cards=[];observed=0
    base=HOME/c/str(s)
    for m in ARMS:
        path=base/(m+".json.gz");seal=base/(m+".seal")
        data=checked_bytes(path)
        assert 0<len(data)<=SMALL and json.loads(checked_bytes(seal))==card(data)
        actual=int.from_bytes(data[-4:],"little");assert 0<actual<=WIDE
        observed+=actual
        cards.append(dict(arm=m,expanded_bytes=actual,files=[dict(name=str(f.relative_to(HOME)),
            stage_path=str((out/f.name).relative_to(ROOT.parent)),**pinned_copy(f,out/f.name))for f in (path,seal)]))
    assert observed>WIDE
    redacted=text.replace(str(ROOT.parent.resolve()),"<LAB>").replace(str(HOME.resolve()),"<WORK>")
    redacted=redacted.replace(str(ROOT.parents[1].resolve()),"<RESEARCH>")
    assert "/workspace/"not in redacted and "/home/"not in redacted
    stopfile=out/"TRANSPORT_STOP.txt"
    put_atomic(stopfile,redacted.encode())
    subject=dict(seed=s,cohort=c,branch=BRANCH,parent=p["parent"],phase=110,anchor=lock,status="INCOMPLETE",
       state="ORIGINAL_MEMBERS_ONLY_NO_COMBINED_CAPSULE",evidence_scope=scope,arms=list(ARMS),trajectories_per_seed=4,member_roles=p["member_roles"],
       checked_seals=cards,reason="ValueError: oversize archive",codec_ceiling=WIDE,
       combined_decoded_bytes=observed,size_basis="per-file gzip ISIZE, confirmed individually in the nonvoting log read",exit_code=stop["close"]["exit"],stopped_utc=stop["close"]["utc"],source_stop=card(checked_bytes(log)),
       redacted_stop=dict(stage_path=str(stopfile.relative_to(ROOT.parent)),**card(checked_bytes(stopfile))),
       substitution=False,reproduced=False,official_votes=False,standard_envelope=False)
    output=out/"FKC-110_UNPACKED_92153.json"
    put_atomic(output,canon(subject))
    print("RAW-ONLY",output.relative_to(ROOT.parent),card(checked_bytes(output)),observed,flush=True)
    cuts={};costs={};reads={};data={};timing={};clocks={}
    for item in cards:
        m=item["arm"];raw=checked_bytes(out/(m+".json.gz"))
        assert card(raw)=={k:item["files"][0][k]for k in ("bytes","sha256")}
        # Bounded one-member read only; never assemble four decoded members.
        import io
        with gzip.GzipFile(fileobj=io.BytesIO(raw))as stream:
            body=stream.read(item["expanded_bytes"]+1)
        assert len(body)==item["expanded_bytes"];del stream
        doc=json.loads(body);del body
        cuts[m],costs[m]=inspect(doc,m,p,s,origin)
        if m=="O":initial=doc["begin"]
        else:assert initial==doc["begin"]
        reads[m],actuals,laws=survey(doc,p)
        data[m]=actuals,laws;timing[m]=doc["periods"];clocks[m]=doc["step_times"]
        del doc
        gc.collect()
    matches=align(data);counts=reads["O"]["counts"];counts["benefit"]=matches["benefit"]
    assert not counts["benefit"]or counts["use"]
    obs=dict(cohort=c,seed=s,history105=p["history105"][str(s)],status="INCOMPLETE",locked_status="INCOMPLETE",
        evidence_scope=scope,reproduced=False,arms=list(ARMS),binding=subject,terminal=cuts,source=origin,steps=timing,
        histories=reads,aligned=matches,counts=counts,resource=costs,step_times=clocks,official_votes=False,
        note="Original rows only; descriptive cards outside the unsealed standard archive and the registered cohort gate.",
        log_cost=dict(cpu_s=time.process_time()-start,wall_s=time.perf_counter()-tic,
                      peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
    packet=out/"NONVOTING_ORIGINAL_LOG.json"
    put_atomic(packet,canon(obs))
    print("NONVOTING",packet.relative_to(ROOT.parent),card(checked_bytes(packet)),counts,obs["log_cost"],flush=True)

def partial(home):
    assert __debug__ and git("rev-parse","HEAD").decode().strip()==lock
    assert home.resolve()==HOME
    p=plan_for(c);check(home)
    assert not (HOME/"confirmatory-reports/92153.json").exists()
    out=ROOT/"results/observation_only_92153"
    subject=json.loads(checked_bytes(out/"FKC-110_UNPACKED_92153.json"))
    partial_log=out/"NONVOTING_ORIGINAL_LOG.json"
    fifth=json.loads(checked_bytes(partial_log))
    assert fifth["binding"]==subject and fifth["status"]=="INCOMPLETE" and not fifth["official_votes"]
    assert subject["state"]=="ORIGINAL_MEMBERS_ONLY_NO_COMBINED_CAPSULE"
    assert not subject["standard_envelope"]and subject['seed']==92153 and not fifth["reproduced"]
    reports=[];receipts=[];dest=results(c)
    for seed in (92113,92123,92131,92143):
        raw=json.loads(checked_bytes(home/"confirmatory-pack"/(str(seed)+".json")))
        report=json.loads(checked_bytes(home/"confirmatory-reports"/(str(seed)+".json")))
        assert report["status"]=="ORIGINAL_LOG_CHECKED" and report["reproduced"]is False
        assert report["binding"]==raw and report["seed"]==seed and report["cohort"]==c
        assert report["history105"]==p["history105"][str(seed)]
        assert raw["seeds"]==[seed]and raw["cohort"]==c
        assert sorted(raw["members"])==sorted(f"{seed}/{m}.json.gz"for m in ARMS)
        file=home/"confirmatory-pack"/raw["name"]
        assert pinned_copy(file,dest/file.name)=={k:raw[k]for k in ("bytes","sha256")}
        receipts.append({**raw,"evidence_status":"ORIGINAL_LOG_CHECKED","reproduced":False})
        reports.append(report)
    all_rows=reports+[fifth]
    assert [r["seed"]for r in all_rows]==p["seeds"]
    groups={k:[r["seed"]for r in all_rows if r["history105"]==k]for k in sorted(set(p["history105"].values()))}
    evidence=dict(interpretation="Only four standard capsules. 92153 separate originals, no combined capsule. No substitution, score, or criterion change. Missing means INCOMPLETE, not a negative vote. A separate descriptive original-log card exists; no replay or new native assessment.",
             cohort=c,status="INCOMPLETE",complete=False,reproduced=False,evidence_scope="ORIGINAL_RUN_ONLY",
             decisions={k:"INCOMPLETE"for k in p["claims"]},strata_by_105=groups,
             thresholds={k:p["minimum"]for k in p["claims"]},lineages=reports,promotion=False,
             histories=p["seeds"],votes={},denominator=5,ordered_originals_only=[s],
             nonvoting_card=dict(name=str(partial_log.relative_to(ROOT.parent)),**card(checked_bytes(partial_log))))
    appendix=dict(cohort=c,all_original_boundaries=[r["terminal"]for r in all_rows],
        normal_envelope_seeds=[r["seed"]for r in reports],
        original_members_only_seeds=[s],
        research_witness="O",original_continuations=[r["terminal"]["O"]for r in all_rows],
        history105=p["history105"],reproduced=False,evidence_scope="ORIGINAL_RUN_ONLY",
        raw_bytes=sum(x["bytes"]for x in receipts),
        separate_gzip_bytes=sum(item["files"][0]["bytes"]for item in subject["checked_seals"]),
        separate_seals_bytes=sum(item["files"][1]["bytes"]for item in subject["checked_seals"]),
        log_cpu_s=sum(y["log_cost"]["cpu_s"]for y in reports),
        separate_log_cpu_s=fifth["log_cost"]["cpu_s"],
        arm_totals={m:{k:sum(r["resource"][m][k]for r in all_rows)
            for k in ("cpu_s","period_cpu_s","wall_s","reviews","restores","physical_rows","bank_growth","decisions","episodes","steps","exec_allocs","theory_allocs")}for m in ARMS},
        scope="Includes separately observed terminal records for custody. Four complete standard packets, one storage-limit exception; three reviews per O,N,L,F arm. Future O inputs from the storage exception remain in a separately labelled stratum. This does not complete the registered comparison or entail scientific reproduction.")
    for name,obj in (("archive_receipts",receipts),("resource_and_scope",appendix),("verification",evidence)):
        data=canon(obj);check(HOME,len(data));put_atomic(dest/(c+"_"+name+".json"),data)
        print(name,card(data),flush=True)

if __name__=="__main__":
    from .meter import memory,now
    start=now();m=memory()
    cost=time.process_time();tic=time.perf_counter()
    cap=3200*1024**2
    resource.setrlimit(resource.RLIMIT_AS,(cap,cap))
    resource.setrlimit(resource.RLIMIT_CPU,(1500,1502))
    assert m["MemAvailable"]>5300000 and m["oom_kill"]==0
    preserve(HOME)
    partial(HOME)
    done=memory();end=now()
    record=dict(start=start,end=end,system_entry=m,system_exit=done,
       cpu_s=time.process_time()-cost,wall_s=time.perf_counter()-tic,
       peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
       explanation="Separate post-stop preservation plus descriptive original-log arithmetic only. Single process; no actor, no simulations or reproduction; logs nested. Resource sampling limited to start and finish; memory includes process maximum.")
    put_atomic(ROOT/"results/observation_only_92153/PRESERVATION_COST.json",canon(record))
    print("STOP RETAINED",record,flush=True)
