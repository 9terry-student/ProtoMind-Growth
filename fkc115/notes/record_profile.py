"""Descriptive grouping of precommitted first-use reports after adjudication.

No raw episodes, evaluator, fitting, procedure execution or alternate actions.
The registered results, not this descriptive profile, determine the decisions.
"""
from collections import Counter,defaultdict
from pathlib import Path
import json,hashlib
path=Path(__file__).resolve().parents[1]/'results'/'confirmatory_verification.json'
records=path.read_bytes();doc=json.loads(records)
assert doc["complete"] and not doc["reproduced"] and len(doc["lineages"])==5
views=defaultdict(Counter);outcomes=defaultdict(Counter)
roles=[];programs={}
for q in doc["lineages"]:
    s=q["seed"];history=q["histories"]["D"]
    for t in history["contacts"]:
        kind="primitive_"+str(t["birth"][1])if t["birth"][1]<2 else "other_producer"
        for group in ["all",kind,"prior_105_"+q["history105"],str(s)]:
            v=views[group]
            v["appointments"]+=1
            v["observed"]+=int(t["physical"][3]=="ANSWER")
            v["direct"]+=int(t["direct"])
            v["new_direct"]+=int(t["new_id"])
            v["two_channel_ready"]+=int(t["dual_ready"])
            v["application_only_return"]+=int(t["states"]["joint"]=="EMIT" and t["direct"])
            v["application_only_exact"]+=int("joint"in t["hits"] and t["direct"])
            if not t["eligible"]:continue
            v["eligible"]+=1
            v["two_channel_ready_eligible"]+=int(t["dual_ready"])
            v["assigned"]+=int(t["lot"]is not None)
            v["joint_hit"]+=int(t["flags"]["joint"])
            v["joint_fit_hit"]+=int(t["flags"]["transfer"])
            v["joint_emission"]+=int(t["states"]["joint"]=="EMIT")
            v["joint_fit_"+t["states"]["joint"]]+=1
            for k,u in t["states"].items():
                outcomes[group][k+"_emitted"]+=int(bool(t["readings"][k]))
                outcomes[group][k+"_hit"]+=int(k in t["hits"])
        if not t["flags"]["transfer"]:continue
        z=t["support"]
        data=dict(program=z["program"],guard=z["guard"])
        key=hashlib.sha256(json.dumps(data,sort_keys=True,separators=(",",":")).encode()).hexdigest()
        programs[key]=data
        y=dict(seed=s,group=q["history105"],period=t["t"],episode=t["ep"],row=t["physical"][2],
          f_x=t["physical"][0],answer=t["physical"][1],origin=t["birth"],formula=key,
          pair=z["pair"],training=t["siblings"],accepted=z["accepted"],adverse=z["adverse"],
          hit=t["hits"],status=z["change"],flags=t["flags"],argument_unseen=t["argument_unseen"])
        roles.append(y)
assert len(roles)==doc["measures"]["transfer"]
assert views["all"]["eligible"]==doc["measures"]["eligible"]
print(json.dumps(dict(kind="DESCRIPTIVE_AFTER_ORIGINAL_BALLOT",independent_reproduction=False,
    source=hashlib.sha256(records).hexdigest(),eligible_forecasts=outcomes,contacts=views,
    transfers=roles,programs=programs),indent=2,sort_keys=True))
