"""Omit single inputs outside the native lineage. Keep original masks and all outcomes."""
import gzip,json
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile,ZipInfo

from fkc046.run import blob
from fkc047.observe import digest
from fkc047.run import load
from fkc053.verify import need,kpair
from fkc054.run import checksum
from fkc056.counterfactual import shadow,show,check_full,outcome
from .run import identity
from .screen import OpenForm

LABELS=("baseline","minus_0","sham_0","minus_1","sham_1")


def reopen(dest,p,s,row):
    """Check only this review's sealed native and assay input; no earlier replay."""
    t=p["periods"];h=p["source_sha256"][str(s)];tag=f"shared-P{t:02d}"
    (att,)=row["verified_replays"]
    r=dest.with_name(dest.name+"-replay")/str(s)/f"verified-P{t:02d}.json.gz"
    need(checksum(r)==att["verified_replay_file_sha256"],"changed new verification seal")
    signed=load(r);binding=signed["binding"]
    entry={k:dest/str(s)/(tag+"."+k+".json.gz") for k in ("checkpoint","trace")}
    need(row["status"]=="SCREEN_SEALED" and row["seed"]==s and row["cohort"]==p["cohort"]
         and row["initial_checkpoint_sha256"]==h and row["period"]==att["period"]==t==binding["period"]
         and row["plan_digest"]==binding["plan_digest"]==digest(p) and binding["identity"]==identity(p,s,h)
         and all(checksum(v)==binding[k+"_sha256"] for k,v in entry.items()),"different native screen exposure")
    del signed
    day=load(entry["trace"]);cp=load(entry["checkpoint"])
    obs=day["constructor_inputs_exact"][str(t)];call=day["calls"][str(t)];show(obs,call)
    choice=row["selection"]
    need(row["end_state_digest"]==cp["state_digest"]==att["actual_state"] and row["acquisition"]==day["acquisition"]
         and digest(obs)==choice["input_sha256"] and digest(call["raw"])==choice["raw_return_sha256"],
         "screen binding does not match exposure")
    return cp["final_checkpoint"],obs,call


def response(folder,binding,cp,obs,original):
    filename=folder/(binding["label"]+".json.gz")
    if not filename.exists():
        out,checked,time=shadow(cp,obs,binding["omitted"],binding["id"])
        if binding["label"]=="baseline":check_full(original,out)
        rec={"binding":binding,"output":out,"proof":checked,"elapsed":time,"output_digest":digest(out)}
        stage=filename.with_suffix(".prepared")
        buf=blob(rec);stage.write_bytes(gzip.compress(buf,compresslevel=6,mtime=0))
        need(gzip.decompress(stage.read_bytes())==buf,"detached archive readback")
        stage.replace(filename)
        print("sealed",binding["id"],len(out["events"]),time["cpu_s"],flush=True)
    record=load(filename)
    need(record["binding"]==binding and record["output_digest"]==digest(record["output"]),"changed detached intervention")
    if binding["label"]=="baseline":check_full(original,record["output"])
    return filename,record


def criterion(runs):
    if not runs:return "NO_PRESELECTED_CASE"
    need(set(runs)==set(LABELS) and runs["baseline"]["exact_present"],"incomplete detached conditions")
    if any(r["unknown"] for r in runs.values()):return "CENSORED_ALIAS"
    if not all(runs[f"sham_{i}"]["equivalents"] for i in (0,1)):return "CONTROL_SENSITIVE"
    if any(runs[f"minus_{i}"]["equivalents"] for i in (0,1)):return "ALTERNATIVE_AVAILABLE"
    return "TWO_LOCAL_DEPENDENCIES"


def archive(folder,s,items,c):
    names={str(s)+"/"+f.name:checksum(f) for f in items}
    name=f"{c}_{s}_detached.zip";fn=folder.parent/name
    if not fn.exists():
        stage=fn.with_suffix(".prepared")
        with ZipFile(stage,"w") as z:
            for f in items:z.writestr(ZipInfo(str(s)+"/"+f.name,date_time=(2026,12,12,0,0,0)),f.read_bytes())
        stage.replace(fn)
    with ZipFile(fn) as z:
        need(len(z.namelist())==len(names) and set(z.namelist())==names.keys()
             and all(sha256(z.read(k)).hexdigest()==v for k,v in names.items()),"detached archive/receipt mismatch")
    return {"name":name,"bytes":fn.stat().st_size,"sha256":checksum(fn),"members":names}


def test(dest,p,s,seal):
    row=json.loads(seal.read_bytes());lock=checksum(seal)
    cp,obs,original=reopen(dest,p,s,row)
    selection=row["selection"];ordinal=selection["chosen_ordinal"]
    candidates=[z for z in selection["reviewed"] if z["status"]=="SELECTED"]
    need(len(candidates)==int(ordinal is not None)==selection["counts"]["preselected"]
         and len(selection["reviewed"])<=p["class_budget"],"unsealed or multiple selected targets")
    folder=dest.with_name(dest.name+"-shadows")/str(s);folder.mkdir(parents=True,exist_ok=True)
    files=[seal];runs={};cpu=0.;c=p["cohort"];t=p["periods"]
    if candidates:
        case,=candidates;key=case["child"];literal=[a["key"] for a in case["participants"]]
        controls=[a["key"] for a in case["controls"]];event=original["events"][ordinal-1]
        need(ordinal==case["constructor_ordinal"]==event["ordinal"] and event["key"]==key
             and list(map(kpair,event["evidence"]["parent_laws"]))==literal
             and len(set(literal+controls))==4 and case["reverse"]["status"]==case["network"]["status"]=="NO_HIT"
             and case["prior_closed_aliases"]==case["alias_unknown"]==[],"ineligible case")
        normal=OpenForm(cp,obs["tools"]);signature=digest(normal.signature(key))
        need(signature==case["child_signature_sha256"],"semantic spelling mismatch")
        omissions=[None,literal[0],controls[0],literal[1],controls[1]]
        for label,law in zip(LABELS,omissions,strict=True):
            label_id=f"075/{c}/{s}/{t}/{label}"
            b={"id":label_id,"label":label,"omitted":law,"seed":s,"period":t,"screen_sha256":lock,
               "input_sha256":selection["input_sha256"],"state_digest":row["end_state_digest"]}
            fn,r=response(folder,b,cp,obs,original);files.append(fn)
            out=r["output"];paid=r["elapsed"];cpu+=paid["cpu_s"]
            hits,lost=normal.equivalents(key,out["raw"])
            for hit in hits:
                if not normal.independently_true(hit):lost.append(hit)
            need((key in hits)==(key in out["raw"]),"lost exact spelling")
            evidence=outcome(out,law,key,literal)
            runs[label]={"omitted":law,"proof":r["proof"],"elapsed":paid,"response_digest":r["output_digest"],
                         "raw_count":len(out["raw"]),"equivalents":hits,"unknown":sorted(lost),
                         "exact_present":key in out["raw"],"exact_outcome":evidence,
                         "detached_file_sha256":checksum(fn)}
            del r,out
        need(digest(obs)==selection["input_sha256"] and digest(original["raw"])==selection["raw_return_sha256"],
             "detached analysis changed native input or output")
    need(checksum(seal)==lock,"preselection changed between interventions")
    receipt=archive(folder,s,files,c)
    verdict=criterion(runs)
    return {"screen":selection,"screen_sha256":lock,"conditions":runs,"archive":receipt,"decision":verdict,
            "H1":verdict=="TWO_LOCAL_DEPENDENCIES","detached_cpu_s":cpu}
