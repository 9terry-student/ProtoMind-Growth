import gzip
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path("wdg_c0")
BASE="35206910260273c608d19a75418e1cfbf54a7217"


def read(path):
    raw=path.read_bytes()
    return json.loads(gzip.decompress(raw) if path.suffix==".gz" else raw)


def main():
    evidence=ROOT/"evidence"
    manifest=read(evidence/"MANIFEST.json")
    paths={evidence/name:d for name,d in manifest["file_sha256"].items()}
    for name in ("REPORT_KO.md","design.json","frozen.json","evidence/MANIFEST.json"):
        p=ROOT/name
        paths[p]=hashlib.sha256(subprocess.check_output(["git","show",BASE+":"+p.as_posix()])).hexdigest()
    for p,expected in paths.items():
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,p
    primary,replay,failed=[read(evidence/(p+".json.gz")) for p in ("primary_raw","replay_raw","v1_preserved")]
    ranked={}
    for panel,x in primary.items():
        ranked[panel]={}
        for arm in ("SAME_CORE_REUSE","SAME_CORE_REUSE_BLOCKED","FRESH_CORE"):
            entries=[e["payload"]["lock"]["prediction"] for e in x["journal"] if e["kind"]=="LOCK"
                     and e["payload"]["lock"]["prediction"]["phase"]=="B_pre"
                     and e["payload"]["lock"]["prediction"]["arm"]==arm]
            assert len(entries)==1
            exported=x["results"]["B_pre"][arm]
            assert exported["truth"]==replay[panel]["results"]["B_pre"][arm]["truth"]
            if x["track"]=="p18":
                point=entries[0]["predictions"]["point"]["shared"]
                truth=exported["truth"]
                n=sum(a[0]!=a[1] for a in truth)
                acc=sum((p[0]>p[1])==(a[0]>a[1]) for p,a in zip(point,truth) if a[0]!=a[1])/n
                z=exported["metrics"]["shared"]
                ranked[panel][arm]={"rank_accuracy":acc,"mse":z["mse"],"success":z["outcome"]["reachable_success_rate"],
                                    "mean_regret":z["outcome"]["mean_regret"]}
            else:
                ranked[panel][arm]={"mse":exported["mse"],"success":exported["goal_success_rate"]}
    print(json.dumps({"archived":{p.as_posix():h for p,h in paths.items()},
        "preserved_v1_failures":{k:v["reason"] for k,v in failed.items() if "reason" in v},
        "descriptive_c0_posthoc":ranked,
        "attribution_limits":["c0 did not export encoder/head/Adam tensors","c0 Track B mask retained base LUT, gamma, coupling and history",
        "c0 observational and goal outcomes use different public tasks","same replay is not a fresh law"]},indent=2))

if __name__=="__main__":
    main()
