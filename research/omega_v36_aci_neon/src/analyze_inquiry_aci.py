"""Analyze true stop costs, root-level adjudication, and old-context witnesses."""
from collections import Counter, defaultdict
import json
import sys

from common_aci import STUDY, dump, holm, np, paired, sha


def read(run):
    grouped=defaultdict(dict)
    for path in sorted((STUDY/"runs"/run).glob("*__*.json")):
        row=json.loads(path.read_bytes())
        ck=path.with_suffix(".npz")
        if sha(ck)!=row["checkpoint_sha256"]:
            raise ValueError(ck)
        summary={}
        with np.load(ck,allow_pickle=False) as cp:
            changes=cp["true_changes_evaluator_only"]
            for name,r in row["arms"].items():
                q=r["questions"]
                tab=cp[name]
                measures=tab[tab[:,5]>=0]
                since=measures[measures[:,0]>=changes[0]] if len(changes) else measures
                pre=measures[measures[:,0]<changes[0]] if len(changes) else measures
                out=r["isolated_actual_stop"]
                min_t=changes[0] if len(changes) else np.inf
                withdraw=[e["at"] for e in r["events"] if e["event"]=="withdraw"]
                safe=[e["at"] for e in r["events"] if e["event"] in {"positive_stop","positive_continues"}]
                summary[name]={
                    "opened":len(q),"valid":sum(x["correct_fixed_panel_and_direction"] for x in q),
                    "decisions":sum(x["decision"]!=0 for x in q),"live_cost":sum(x["used"] for x in q),
                    "reasons":dict(Counter(x["stop_reason"] for x in q)),
                    "spanned_hidden_change":sum(x["true_changed"] for x in q),
                    "revised":sum(e["event"]=="revision" for e in r["events"]),
                    "correct_withdrawal":any(t>=min_t for t in withdraw),
                    "early_withdrawal":any(t<min_t for t in withdraw),
                    "stopped_on_win":len(safe),"held_changed":float(np.mean(since[:,5])),
                    "held_old_prediction":float(np.mean(since[:,6])),
                    "held_before_change":float(np.mean(pre[:,5])),
                    "whole_held":float(np.mean(measures[:,5])),
                    "cpu":r["cpu"],"unique_life_observations":r["unique_life_observations"],
                    "original_witness":r["original_witness"],"retained_witness":r["retained_witness"],
                    "isolated_actual_stop":{k:{"used":v["used"],"valid":v["correct_fixed_panel_and_direction"],
                                                "decision":v["decision"],"right_censored":v["stop_reason"]!="evidence"}
                                               for k,v in out.items()}}
        grouped[row["family"]][row["root"]]=summary
    return grouped


def analyze(run):
    groups=read(run)
    totals={}
    for f,jobs in groups.items():
        totals[f]={}
        for arm in next(iter(jobs.values())):
            all_rows=[x[arm] for x in jobs.values()]
            keys=[k for k,v in all_rows[0].items() if isinstance(v,(int,float,bool)) and all(r[k] is not None for r in all_rows)]
            totals[f][arm]={k:float(np.mean([r[k] for r in all_rows])) for k in keys}
    def test(key, a, b, families=None):
        byroot=defaultdict(list)
        for f,lives in groups.items():
            if families is not None and f not in families:
                continue
            for r,jobs in lives.items():
                byroot[r].append(float(jobs[a][key])-float(jobs[b][key]))
        return paired({k:float(np.mean(v)) for k,v in byroot.items()})
    comparisons={
        "early_valid":test("valid","Early","Late"),
        "early_cost":test("live_cost","Random","Early"),
        "adequacy_withdrawal":test("correct_withdrawal","Persistent","StopOnWin",{"bothWrong"}),
        "adequacy_false":test("early_withdrawal","Persistent","StopOnWin",{"sustained"}),
        "revision_changed":test("held_changed","NoRevision","Persistent",{"sustained","bothWrong","noisy","recurrence","fast"}),
        "revision_old_prediction":test("held_old_prediction","Persistent","NoRevision",{"sustained","bothWrong","noisy","recurrence","fast"})}
    holm(list(comparisons.values()))
    stops={}
    for arm in ("Disagreement","Fixed","Random"):
        retrieved=[r["Early"]["isolated_actual_stop"][arm] for g in groups.values() for r in g.values()
                   if arm in r["Early"]["isolated_actual_stop"]]
        stops[arm]={"eligible":len(retrieved),"observations":sum(r["used"] for r in retrieved),
                    "valid":sum(r["valid"] for r in retrieved),"censored":sum(r["right_censored"] for r in retrieved)}
    return {"run":run,"registration":comparisons,"families":totals,"isolated":stops,"root_rows":dict(groups)}


if __name__=="__main__":
    run=sys.argv[1]
    out=STUDY/"reports"/f"{run}_summary.json"
    if out.exists():
        raise FileExistsError(out)
    result=analyze(run)
    dump(out,result)
    for k,v in result["registration"].items():
        print(k,v["mean"],v["ci95"],v["holm"])
    print(result["isolated"])
