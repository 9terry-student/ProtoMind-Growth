"""Independent readback of the deployed rollback and original ACI birth context."""
from collections import Counter, defaultdict
import json

from common_mdi import DEV, STUDY, np, write_json
from core_mdi import features, pred
from run_inquiry import World, basis
from world_mdi import PANEL

DATA=STUDY/"runs"/"mdiRep002"


def main():
    result=Counter()
    sites=[]
    for p in sorted(DATA.glob("relapse__*.json")):
        row=json.loads(p.read_bytes())
        with np.load(p.with_suffix(".npz"),allow_pickle=False) as d:
            for event in row["events"]:
                if event["event"]!="withdraw":
                    continue
                t=event["at"]
                late=t>=DEV["change"]+128
                chosen=row["selections"][t//8]
                order=d["order"].tolist()
                chosen_pred=d["panel_prediction"][t//8,:,order.index("mdi")]
                witness=pred(features(PANEL),d["bank"][-1])
                exact=bool(np.array_equal(chosen_pred,witness))
                if chosen=="hold":
                    assert exact
                result["actual_withdrawals"]+=1
                result["after_actual_return"]+=int(late)
                result["exact_parent_deployed"]+=int(exact)
                result["before_actual_return"]+=int(not late)
                sites.append({"root":row["root"],"at":t,"after_actual_return":late,
                              "logged_fallback":event["fallback"],"selected":chosen,"exact_parent":exact})
    stats=defaultdict(lambda:defaultdict(list))
    for p in sorted(DATA.glob("v36_revision_*.json")):
        row=json.loads(p.read_bytes())
        valid=row["counterfactual"]
        if valid is None:
            continue
        w=World(row["family"],row["root"])
        panel=basis(w.panel_sensor,w.panel)
        correct=w.law(79,w.panel_sensor,w.panel)
        with np.load(p.with_suffix(".npz"),allow_pickle=False) as d:
            for name in valid["panel"]:
                stats[row["family"]][name].append(float(((pred(panel,d[name].T).T-correct)**2).mean()))
    values={f:{name:float(np.mean(values)) for name,values in modes.items()} for f,modes in stats.items()}
    write_json(STUDY/"reports"/"FUNCTIONAL_READBACK.json",{"relapse":dict(result),"events":sites,
               "v36_birth_context":values,"v36_field_note":"Raw old_witness field evaluates the last evaluator regime before the withdrawal. This correction uses the frozen predictor’s actual 80-row birth context. No raw run data changed."})


if __name__=="__main__":
    main()
