"""Read-only original SRI raw and instrumented v3.5 replays on four archived DEV cases."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile

from common_aci import STUDY, dump, np, sha
import active_sri as sri


def hashes(path):
    filenames = sorted(path.glob("SRI_CHECKPOINTS.zip.part*"))
    aggregate = hashlib.sha256()
    for file in filenames:
        with file.open("rb") as reader:
            while chunk := reader.read(1024*1024):
                aggregate.update(chunk)
    expected = (path/"SRI_CHECKPOINTS_REASSEMBLE.txt").read_text().split()[0]
    return {"aggregate":aggregate.hexdigest(),"expected":expected,"match":aggregate.hexdigest()==expected,
            "members":{f.name:sha(f) for f in filenames}}


def archive_metrics(rows):
    reasons = {}
    probes = []
    replay_mat = []
    true_first, true_last, delay = [], [], []
    unresolved = 0
    for rec in rows:
        edges=np.asarray(rec["edges"])
        pol=rec["policies"]["Inquiry"]
        for q in pol["questions"]:
            t=int(q["seen"])
            r=q["outcome"] or "life_end"
            reasons[r]=reasons.get(r,0)+1
            actions=np.asarray(q["actions"])
            changes=edges[(edges>t)&(edges<edges[-1])]
            if q["outcome"] != "decided":
                unresolved += 1
            true_last.append(bool(len(changes) and changes[0]<t+len(actions)))
            if len(changes):
                true_first.append(int(changes[0])-t)
            delay.append(t-int(edges[np.searchsorted(edges,t,side="right")-1]))
            for begin in range(0,len(actions)-7,8):
                probes.append(sum(np.abs(actions[begin:begin+8])<=.5)>=4)
        for s in rec["replay"]:
            t=s["t"]
            replay_mat.append(bool(np.any(edges[1:-1]==t+1)))
    return {"lives":len(rows),"question_reasons":reasons,"questions_spanning_actual_change":sum(true_last),
            "question_packets":len(probes),"ordinary_gate_opportunity_packets":int(sum(probes)),
            "nondecisions":unresolved,"median_question_age_at_open":float(np.median(delay)),
            "median_true_time_left":float(np.median(true_first)),"replay_snapshots":len(replay_mat),
            "replay_regime_identity_off_by_one":sum(replay_mat)}


def recheck(rec):
    original=sri.ActiveCore
    class Instrumented(original):
        def __init__(self,*args):
            super().__init__(*args)
            self.all_entries={}
        def end_segment(self,point):
            before=self.segment_count
            super().end_segment(point)
            if self.segment_count>before:
                last=self.library[-1]
                self.all_entries[last.label] = {"regime":int(last.regime),"at":int(self.seen)}
    sri.ActiveCore=Instrumented
    try:
        world=sri.ActiveWorld(rec["family"],rec["root"])
        core, _, _, act, X, Y=sri.run_policy(world,"Inquiry")
    finally:
        sri.ActiveCore=original
    stored=rec["policies"]["Inquiry"]
    fresh=core.all_entries
    end={m.label:{"regime":int(m.regime),"at":-1} for m in core.library}
    recurrences=[(a,b,k) for (a,b,k), seg in zip(zip(rec["edges"],rec["edges"][1:],rec["schedule"]),stored["segments"])
                 if seg["recurrent"]]
    def count(entries):
        return sum(any(c["event"] in ("question_decided","assign_by_evidence","commit_early")
                       and a<=c["seen"]<b+8 and entries.get(c.get("kept",c.get("explanation")),{}).get("regime")==k
                       for c in core.chain) for a,b,k in recurrences)
    starts=[]
    for s in core.snapshots:
        t=int(s["t"])
        assert np.array_equal(X[t],s["x"][-1]) and Y[t]==s["y"][-1]
        corrected=dict(s,t=t+1)
        if corrected["t"]>=len(X):
            continue
        exact=sri.replay(world,corrected,"Inquiry")
        old=sri.replay(world,s,"Inquiry")
        starts.append({"old_t":t,"corrected_t":t+1,"old":old,"corrected":exact,
                       "last_observation_in_snapshot":True,
                       "prefix_matches_next_step":bool(float(X[t+1,9])==float(X[t,4]) and float(X[t+1,10])==float(Y[t]))})
    return {"root":rec["root"],"family":rec["family"],
            "same_training_hash":sri.array_hash([X,Y])==stored["train_sha"],
            "same_chain":core.chain==stored["chain"],"recurrences":len(recurrences),
            "terminal_recovery":count(end),"all_entry_recovery":count(fresh),"catalogue":fresh,
            "archived_count":len(fresh),"terminal_count":len(end),"replays":starts}


if __name__=="__main__":
    source=Path(sys.argv[1])
    out=STUDY/"reports"
    out.mkdir(exist_ok=True)
    with zipfile.ZipFile(source/"SRI_CPU_DEV.zip") as z:
        members=[p for p in z.namelist() if "/sriActiveRep001/active" in p and p.endswith(".json")]
        rows=[json.loads(z.read(p)) for p in members]
    summary={"cpu_zip_sha256":sha(source/"SRI_CPU_DEV.zip"),
             "original_patch_sha256":sha(source/"omega_v35_sri_neon.patch"),
             "checkpoint_reassembly":hashes(source),"archive":archive_metrics(rows),
             "instrumented":[recheck(next(r for r in rows if r["family"]==f and r["root"]==110451))
                             for f in sri.FAMILIES]}
    dump(out/"sri_audit_original.json",summary)
    print(summary["archive"],flush=True)
