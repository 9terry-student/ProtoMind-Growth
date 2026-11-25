"""Read-only prior archive audit and a focused old forecast-to-action diagnostic."""
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

from wdg_c3.analyze import normalize_journal
from wdg_c11.verify import archive
from wdg01a.common import encode,check

HERE=Path(__file__).resolve().parent
E=HERE/"evidence"
PARENT="f04a1e88237d34f29ecaebf0678806e57aae7053"


def save(name,x):
    with (E/name).open("xb") as f:
        f.write(encode(x)+b"\n")


def prior():
    r=archive(Path("C:/ProtoMind-01c11-c12-api-readback.zip"),PARENT)
    check(r["archive_sha256"]=="c5c156da523929f74cc94bc0cb3af1ec6ef3dddc4d5f484ad7eec89a103a6243","published hash")
    save("prior_custody.json",r|{"api_redownload_verified":True,"drive":"1EaAfdizq61qKY2p1j0IjRRY8X492X2zv",
                                  "existing_experiment_reexecuted":False,"original_restore_failures_preserved":2})


def diagnose():
    all_rows=[]
    full={}
    for family in ("delay","hysteresis"):
        path=HERE.parent/f"wdg_c11/evidence/{family}_primary.json.gz"
        raw=path.read_bytes()
        full[family]=sha256(raw).hexdigest()
        for row in json.loads(gzip.decompress(raw)):
            if row["world"]["kind"] not in ("shared","revision"):
                continue
            for seal,out in normalize_journal(row["journal"]):
                meta=seal["predictions"]
                if meta["operation"]!="sealed_closed_loop_step" or meta["input"]["time"]!=0:
                    continue
                d=meta["input"]
                a,b="bank","content_replaced"
                check(d["observations"][a]==d["observations"][b],"first inputs differ")
                p=d["predictions"]
                act=d["actions"]
                value=out["outcome"]
                all_rows.append({"root":row["root"],"changed_forecast":p[a]!=p[b],"changed_action":act[a]!=act[b],
                                 "cost_delta":value[b]["cost"]-value[a]["cost"]})
    changed=[r for r in all_rows if r["changed_forecast"]]
    save("prior_first_action_analysis.json",{"origin":"retrospective; no new experiment and no pooled new world",
          "source":full,"root_count":len({r["root"] for r in all_rows}),"first_decisions":len(all_rows),
          "forecasts_changed":len(changed),"actions_changed_among_changed_forecasts":sum(r["changed_action"] for r in changed),
          "unchanged_action_among_changed_forecasts":sum(not r["changed_action"] for r in changed),
          "by_root_and_opportunity":all_rows})


def ops():
    a,b=[json.loads(Path(f"C:/pm-wdg-c12-ops-{k}.json").read_bytes()) for k in ("before","after")]
    protected=("refs","operating_checkout","current_cycle","cursor","roles","quota","research_memory","ledger",
               "remote","unknown_outcomes","official_status","protected","publication")
    def t(x):
        return [{k:v[k] for k in ("name","repeat","multiple_instances")} | {"enabled":v["state"]!="Disabled"}
                for v in x["scheduler"]]
    save("operations.json",{"protected_identical":{k:a[k]==b[k] for k in protected},
         "schedules_identical":t(a)==t(b),"remote_intents_identical":a["leases"]["remote_intents"]==b["leases"]["remote_intents"],
         "before_leases":a["leases"],"after_leases":b["leases"],"time":[a["finished_utc"],b["finished_utc"]],
         "observed":{k:b[k] for k in protected},"driver":b["driver"],"provider":"NOT_EXECUTED. Local preserved receipts only.",
         "research_mutations":0,"kaggle_submissions":0,"official_seed_access":0})


if __name__=="__main__":
    import sys
    {"prior":prior,"diagnose":diagnose,"ops":ops}[sys.argv[1]]()
