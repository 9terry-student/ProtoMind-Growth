"""After-closure, nonvoting, bounded read of descriptive first-use fitting logs only.

Use the sealed native D member, not a restored actor. Consume signed rows
and proposal/guard outcomes that already exist. No new fitting, projection,
execution, evaluator, alternative actions, program reconstruction or votes.
"""
from pathlib import Path
from collections import Counter
from hashlib import sha256
import gzip,json,resource,sys,time
ROOT=Path(__file__).resolve().parents[1]
BEGIN=b'"transfer_fit":'
END=b',"turns":['

def read_recorded_fits(path):
    # 115 is the first schema carrying these fields. Each sealed chronological
    # page is sorted strict JSON, with "turns" following the fit block.
    with gzip.open(path,"rb")as f:
        pending=b"";recording=False
        while (piece:=f.read(131072)):
            pending+=piece
            while True:
                if not recording:
                    pos=pending.find(BEGIN)
                    if pos<0:
                        pending=pending[1-len(BEGIN):]
                        break
                    pending=pending[pos+len(BEGIN):];recording=True
                pos=pending.find(END)
                if pos<0:
                    assert len(pending)<=24*1024*1024
                    break
                yield json.loads(pending[:pos])
                recording=False;pending=pending[pos+len(END):]
        assert not recording

def records(report):
    seed=report["seed"]
    loc=ROOT.parents[1]/"fkc115-machine/confirmatory"/str(seed)/"D.json.gz"
    h=sha256()
    with loc.open("rb")as stream:
        while(piece:=stream.read(524288)):h.update(piece)
    assert h.hexdigest()==report["binding"]["D"]["members"][str(seed)+"/D.json.gz"]
    q=report["histories"]["D"];windows=[];breakdown=[]
    for fit in read_recorded_fits(loc):
        t=fit["period"];z=fit["models"]
        assert fit["through"]==report["steps"][str(t)][1]
        assert len(z)==q["family_tally"][str(t)]["families"]
        named=z.get("1")
        primary=named["joint"]["learner"] if named else None
        windows.append(dict(cut=t,primitive_1=None if not primary else
              dict(training=len(named["rows"]),selected=primary["code"],guard=primary["guard"],
                   pair=primary["pair"],status=named["joint"]["status"],accepted=len(primary["support"]),
                   adverse=len(primary["adverse"])),nonprimitive_two_channel_active=sum(
                  int(k)>=2 and bool(m["joint"]["learner"]) and
                  m["joint"]["learner"]["channels"]==[0,1] and m["joint"]["learner"]["assembled"]
                  for k,m in z.items())))
        for contact in q["contacts"]:
            if contact["cut"]!=t or not contact["eligible"]:continue
            a=contact["birth"][1];g=z[str(a)];roles=g["rows"]
            assert len(roles)==contact["siblings"]
            n=len(roles);nx=len({r[4]for r in roles});ny=len({r[5]for r in roles})
            fit0=g["joint"];view=fit0["learner"];table=fit0["assessed"]
            status=contact["states"]["joint"]
            if ny==1:reason="invariant_output"
            elif not table:reason="no_candidate_in_bounded_pool"
            elif not view:reason="no_accepted_scope"
            elif status!="EMIT":reason=status
            else:reason="exact"if contact["flags"]["transfer"]else"wrong"
            breakdown.append(dict(cut=t,row=contact["physical"][2],producer=a,condition=reason,
                proposals=len(table),positive_largest=max([r[2]for r in table],default=0),
                training=n,arguments=nx,outputs=ny,
                unrestricted_hit="unrestricted"in contact["hits"]))
    assert [w["cut"]for w in windows]==[312,316,320]
    assert len(breakdown)==report["counts"].get("eligible",0)
    return dict(seed=seed,member=h.hexdigest(),windows=windows,opportunities=breakdown)

if __name__=="__main__":
    resource.setrlimit(resource.RLIMIT_AS,(326*1024**2,326*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(45,48))
    tic=time.process_time()
    raw=(ROOT/"results/confirmatory_verification.json").read_bytes();d=json.loads(raw)
    assert d["complete"]and not d["reproduced"]and len(d["lineages"])==5
    terms=[records(q) for q in d["lineages"]];rows=[r for q in terms for r in q["opportunities"]]
    print(json.dumps(dict(role="NONVOTING_EXISTING_LOG_ONLY",source_sha=sha256(raw).hexdigest(),
         contacts_by_status={k:dict(Counter(r["condition"]for r in rows
            if (r["producer"]>=2)==(k=="acquired"))) for k in ("acquired","primitive")},
         histories=terms),indent=2,sort_keys=True))
    print("Optional literal log only",time.process_time()-tic,resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,file=sys.stderr)
