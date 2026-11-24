"""Prospectively chosen saved Primary state; no learning is replayed."""
from pathlib import Path
import json
from tempfile import TemporaryDirectory
from wdg01a.common import check, encode
from wdg_c2.run_successor import extract
from wdg_c4.runtime import ROOT,launch,validate_export
from wdg_c4.run_tb import native,public
from wdg_c4.run_p18 import enter

D=Path.home()/".local/state"
CFG=json.loads((ROOT/"wdg_c4/design.json").read_bytes())

def load(root):
    return json.loads((root/"result.json").read_bytes())

def locked(row):
    return [item["payload"]["lock"]["prediction"]["predictions"]
            for item in row["journal"] if item["kind"]=="LOCK"]

def verify_tb(folder):
    seed=CFG["tb"]["roots"][0]
    root=D/"wdg-c4-tb-primary-v2"/str(seed)
    scope=load(root)["branches"]["SUSTAINED"]
    cut=scope["artifacts"]["native"]
    path=root/cut["path"]
    validate_export(path,cut)
    p={"tasks":[public(x) for x in scope["targets"]],"cases":[]}
    pred=locked(scope)[-1]["plans"]["native"]
    with launch("tb",folder/"tb",restore=path) as (w,_):
        native(w,CFG["tb"])
        check(w("restore",sha=cut["sha256"],external=True)==cut["state"],"native state changed")
        check(w("measures",public=p)==pred,"restored action or forecast differs")
    return {"root":seed,"condition":"SUSTAINED","actual_binary_sha256":cut["sha256"],
            "full_state_action_and_forecast_equal":True}

def verify_p18(folder):
    seed=CFG["p18"]["roots"][0]
    root=D/"wdg-c4-p18-primary-v2"/str(seed)
    scope=load(root)["views"]["NATIVE"]
    cut=scope["checkpoint"]
    path=root/cut["path"]
    validate_export(path,cut)
    goal=[x for x in locked(scope) if isinstance(x.get("predictions"),dict)
          and "H006_NATIVE" in x["predictions"]][-1]
    payload,pr=folder/"native",folder/"native-prior"
    source=CFG["p18"]["source"]
    extract(source,["p18_wdg01_h006/core.py","p18_wdg01_h006/neural.py","p18_open_concept_h004/wire.py"],payload)
    extract(source,["p18_wdg01_h006/H006_PROTOCOL.json"],pr)
    q=folder/"public.json"
    q.write_bytes(encode({"bounds":json.loads((pr/"p18_wdg01_h006/H006_PROTOCOL.json").read_bytes())["bounds"]}))
    with launch("p18",folder/"p18",source=payload,prior=q,restore=path) as (w,_):
        enter(w,seed+CFG["p18"]["seed_offset"],CFG["p18"])
        check(w("restore",sha=cut["sha256"])==cut["state"],"native state changed")
        for arm,expected in goal["predictions"].items():
            check(w("forecast",arm=arm,x=goal["input"])["pred"]==expected,
                  "restored H006 prediction differs")
    return {"root":seed,"condition":"NATIVE","actual_binary_sha256":cut["sha256"],
            "all_sealed_arms_forecast_equal":True}

def main():
    with TemporaryDirectory() as path:
        folder=Path(path)
        ret={"tb":verify_tb(folder),"p18":verify_p18(folder)}
    print(json.dumps(ret,indent=2))

if __name__=="__main__":main()
