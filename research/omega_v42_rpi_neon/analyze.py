"""Frozen RPI paired-root inference and treatment-blind calibration."""
import argparse
import csv
import json
from pathlib import Path

from runner import CONTRACT,digest,encode,put,read,semantics,sha,stamp
import numpy as np
from scipy.stats import t

LONG=("delay","integrator","variable")
DIRECT=("window96","kernel","full_prefix","history_gru")
NEED=("needed","partial","recurrent")


def effects(row):
    s,g,f=(row[k] for k in ("state","growth","transfer"))
    def sr(arm,case=LONG,key="risk"):
        return np.mean([s[w]["arms"][arm][key] for w in case])
    def intr(arm,key="pair_risk"):
        return np.mean([s[w]["interventions"][arm][key] for w in LONG])
    def grow(arm,case=NEED,key="risk"):
        waves=[z[key] for w in case for z in g[w]["arms"][arm] if z["start"]>=216 and
               (w in ("stable","noise") or z["regime_evaluator"] != 2 or w=="needed")]
        return np.mean(waves)
    def tr(arm,worlds=("remap","both"),key="long",n="24"):
        return np.mean([f[w]["results"][n][arm][key] for w in worlds])
    def common(arm,worlds=("needed","partial")):
        return np.mean([g[w]["common"]["arms"][arm]["risk"] for w in worlds])
    return [
        sr("window32",key="pair_risk")-sr("learned",key="pair_risk"),
        sr("learned",key="pair_score"),
        sr("observation_only",("integrator",),"pair_risk")-sr("learned",("integrator",),"pair_risk"),
        sr("action_shuffle",("integrator",),"pair_risk")-sr("learned",("integrator",),"pair_risk"),
        *[intr(arm)-intr("actual") for arm in ("reset","recent32","replace","random")],
        intr("reset")-intr("restored"),
        intr("reset","target_risk")-intr("actual","target_risk"),
        [sr(arm)-sr("learned") for arm in DIRECT],
        [sr(arm,("markov","short"))-sr("learned",("markov","short")) for arm in DIRECT],
        grow("grow",key="accepted")-grow("grow",("noise","stable"),"accepted"),
        grow("retain")-grow("grow"),
        grow("grow",key="ablated")-grow("grow"),
        *[grow(arm)-grow("grow") for arm in ("wide","unconditional","shuffle")],
        tr("naive")-tr("aligned"),
        tr("sham")-tr("aligned"),
        tr("naive",("unsupported",))-tr("aligned",("unsupported",)),
        [tr(arm,("same","shift"),"short")-tr("aligned",("same","shift"),"short") for arm in ("afi","history_direct")],
        [tr(arm,("same","shift"))-tr("aligned",("same","shift")) for arm in ("afi","history_direct")],
        [tr(arm,("shift","both"),n="72")-tr("aligned",("shift","both"),n="72") for arm in ("training_blanked","no_adapt")],
        [common(a)-common("induced") for a in ("pool","covariance")],
        float(g["needed"]["common"]["selected"])-float(g["nonshared"]["common"]["selected"]),
    ]


def records(directory):
    p=json.loads((directory/"PROVENANCE.json").read_bytes())
    c=json.loads((directory/"COMPLETE.json").read_bytes())
    assert c["n"]==len(p["roots"])
    out=[]
    for root in p["roots"]:
        file=directory/f"root-{root}.json.gz"
        row=read(file)
        w=c["witness"][str(root)]
        assert row["root"]==root and digest(file)==w["raw"] and sha(encode(semantics(row)))==w["meaning"]
        out.append(row)
    return p,out


def lock(path,output):
    p,r=records(path)
    assert p["stage"]=="cal"
    units=[float(np.mean([x["y"][-1]**2 for x in w["source"]])) for row in r for w in row["state"].values()]
    evidence={"id":"rpiCalibration001","at_kst":stamp(),"freeze":p["freeze"],"count":len(r),
              "observed_terminal_energy_blind_median":float(np.median(units)),"range":[min(units),max(units)],
              "contract_unchanged":True,"precision":"48 roots. Approx 80% power for effects about .59 paired SD above floor under ~40 tests.",
              "raw_summary_sha256":digest(path/"COMPLETE.json")}
    put(output,evidence)


def mean_cells(raw):
    summary={}
    for track in ("state","growth","transfer"):
        section={}
        for w in raw[0][track]:
            rows=[r[track][w] for r in raw]
            if track=="state":
                section[w]={"lower_bound":float(np.mean([r["window_lower_bound"] for r in rows])),
                            "arms":{arm:{m:float(np.mean([z["arms"][arm][m] for z in rows]))
                                         for m in ("risk","pair_risk","source_cpu","eval_cpu")}
                                    for arm in rows[0]["arms"]},
                            "interventions":{arm:{m:float(np.mean([z["interventions"][arm][m] for z in rows]))
                                for m in ("pair_risk","target_risk","cpu")} for arm in rows[0]["interventions"]}}
            elif track=="growth":
                section[w]={"arms":{arm:{m:float(np.mean([p[m] for z in rows for p in z["arms"][arm][1:]]))
                                        for m in ("risk","trigger","accepted","cpu","parameters")} for arm in rows[0]["arms"]},
                            "common_rate":float(np.mean([z["common"]["selected"] for z in rows])),
                            "common_risk":{a:float(np.mean([z["common"]["arms"][a]["risk"] for z in rows]))
                                         for a in rows[0]["common"]["arms"]}}
            else:
                section[w]={n:{arm:{m:float(np.mean([z["results"][n][arm][m] for z in rows]))
                                    for m in ("short","long","terminal","rank_accepted","core_cpu","eval_cpu")}
                                for arm in rows[0]["results"][n]} for n in ("24","72")}
        summary[track]=section
    return summary


def analyze(path,output):
    p,raw=records(path)
    endpoints=json.loads(CONTRACT.read_bytes())["endpoints"]
    paired=[effects(row) for row in raw]
    assert len(endpoints)==len(paired[0])
    n=len(raw)
    family=sum(np.asarray(x).size for x in paired[0])
    critical=t.ppf(1-.05/(2*family),n-1)
    tests=[]
    for j,(label,group,floor) in enumerate(endpoints):
        a=np.array([e[j] for e in paired]).reshape(n,-1)
        mu=a.mean(axis=0)
        se=a.std(axis=0,ddof=1)/np.sqrt(n)
        lo,hi=float(min(mu-critical*se)),float(min(mu+critical*se))
        ordinary=t.ppf(.975,n-1)*se
        tests.append({"key":label,"hypothesis":"H42-"+group,"floor":floor,"mean":float(min(mu)),
                      "simultaneous":[lo,hi],"ordinary":[float(min(mu-ordinary)),float(min(mu+ordinary))],
                      "components":mu.tolist(),"primitive_shape":len(mu),"largest_paired_sd":float(max(se)*np.sqrt(n)),
                      "verdict":"descriptive" if p["stage"]!="rep" else
                      "support" if lo>floor else "failed_magnitude" if hi<floor else "inconclusive"})
    put(output,{"id":p["id"],"n":n,"stage":p["stage"],"family_primitives":family,
                "endpoints":tests,"means":mean_cells(raw),"raw_sha256":digest(path/"COMPLETE.json")})
    with output.with_suffix(".csv").open("x",encoding="utf8",newline="") as f:
        writer=csv.writer(f,lineterminator="\n")
        writer.writerow(["root","endpoint","comparison_component","effect"])
        for row,e in zip(raw,paired):
            for (key,_,_),a in zip(endpoints,e):
                for j,v in enumerate(np.atleast_1d(a),1):
                    writer.writerow([row["root"],key,j,v])


def main():
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path); p.add_argument("output",type=Path)
    p.add_argument("--lock",action="store_true")
    a=p.parse_args()
    (lock if a.lock else analyze)(a.run,a.output)


if __name__=="__main__":
    main()
