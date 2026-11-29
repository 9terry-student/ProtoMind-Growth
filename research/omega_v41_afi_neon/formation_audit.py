"""Diagnostic separation of rare adoption from the value of generated features."""
import argparse
from pathlib import Path

from runner import digest, put, read
from formation import rows, fit, independent
import numpy as np


def audit(data):
    output = {}
    for world, trial in data["formation"].items():
        timeline = trial["timeline"]
        obs, a = np.array(timeline["observations"]), np.array(timeline["actions"])
        cut = timeline["true_boundaries_evaluator"]
        source = trial["source"]
        base, mean, std = (np.array(source[k]) for k in ("base","mean","scale"))
        normalizer = source["normalizer"]
        series = {}
        for arm in ("counter","permuted","unconditional","flat"):
            new = []
            for row, old in zip(trial["arms"][arm], trial["arms"]["retain"]):
                start = row["start"]
                test = timeline["panels_evaluator"][int(np.searchsorted(cut,start+35)-1)]["unseen"]
                panel = {"unseen": tuple(np.asarray(v) for v in test)}
                x, action, y = rows(obs,a,np.array(row["fit_times"]),mean,std)
                axis = np.array(row["axis"])
                candidate = fit(x,action,y,base,axis)
                force = independent(candidate,axis,panel,mean,std,normalizer)["unseen"]["risk"]
                risk_before = old["risk"]["unseen"]["risk"]
                new.append({"start":start, "forced_gain":risk_before-force, "accepted":row["accepted"],
                            "trigger":row["trigger"], "validation_gain":row["validation_gain"]})
            series[arm] = new
        output[world] = series
    return output


def main():
    p = argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("output",type=Path)
    a = p.parse_args()
    root_map = {}
    for file in sorted(a.run.glob("root-*.json.gz")):
        r = read(file)
        root_map[r["root"]] = audit(r)
    summary = {}
    for world, ws in next(iter(root_map.values())).items():
        summary[world] = {}
        for name in ws:
            z = [r[world][name][i] for r in root_map.values() for i in range(1,6)]
            summary[world][name] = {k:float(np.mean([q[k] for q in z])) for k in
                                    ("trigger","accepted","forced_gain","validation_gain")}
    put(a.output, {"id":"afiFormationAudit001","source_complete_sha":digest(a.run/"COMPLETE.json"),
                   "summary":summary,"roots":root_map})


if __name__=="__main__":
    main()
