"""Calibration measured strictly on old P260 pilot inputs, before confirmatory access."""
import sys
from fkc058.run import write
from . import index
from .control import controls
from .evidence import pilot_probe
from .run import plan_for
from .source import ROOT,operational


if __name__=="__main__":
    p=plan_for("pilot");out={"status":"PILOT_ONLY","controls":controls(),"lineages":[]}
    for s in p["seeds"]:
        cp,h=operational(p,s);record=pilot_probe(cp["final_checkpoint"],index.read(p,s),p)
        out["lineages"].append({"seed":s,"source":h,"response":record});print(s,record,flush=True)
    write(ROOT/"results"/"pilot_controls.json",out)
