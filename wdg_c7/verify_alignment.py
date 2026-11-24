
"""Verify independent rerun and archive the sensor/action remapping diagnostic."""
import gzip
import json
from pathlib import Path
from statistics import mean

from wdg01a.common import check,encode
from wdg_c3.analyze import normalize_journal
from wdg_c7.alignment import SOURCES,CONDITIONS
from wdg_c7.run import HERE,read
from wdg_c7.verify import save,write

def normalized(x):
    return {**{k:v for k,v in x.items() if k not in ("conditions","cost")},
        "conditions":{k:{**{f:y for f,y in v.items() if f!="journal"},"journal":normalize_journal(v["journal"])}
                      for k,v in x["conditions"].items()}}

cfg=read(HERE/"design.json")
keys=[str(next(s["root"] for s in cfg["roots"] if s["kind"]==k)) for k in SOURCES]
rows={}
for kind in ("primary","replay"):
    path=Path.home()/f".local/state/wdg-c7-alignment-{kind}-v1"
    rows[kind]={k:read(path/k/"result.json") for k in keys}
    save(HERE/"evidence"/f"alignment_{kind}.json.gz",gzip.compress(encode(rows[kind])+b"\n",mtime=0))
match={k:normalized(rows["primary"][k])==normalized(rows["replay"][k]) for k in keys}
check(all(match.values()),"alignment scientific Replay mismatch")
notes={}
for k,x in rows["primary"].items():
    views={}
    for name,v in x["conditions"].items():
        t=v["holdout"]
        views[name]={"approved":v["approved"],"applied":v["applied"],"selected":v["candidate"],
                     "identity_regret":t["identity"]["regret"],"after_regret":t[v["applied"]]["regret"],
                     "identity_mse":t["identity"]["mse"],"after_mse":t[v["applied"]]["mse"]}
    notes[k]={"kind":x["kind"],"conditions":views,"source_state_sha256":x["source_state_sha256"]}
out={"matches":match,"roots":notes,"costs":{k:{c:sum(x["cost"][c] for x in v.values()) for c in ("cpu","eval_cpu")}
                                         for k,v in rows.items()},"new_independent_roots":0}
write("alignment_summary.json",out)
print(json.dumps(out,indent=2))
