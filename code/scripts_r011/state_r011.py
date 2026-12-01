"""Write R011_EXECUTION_STATE.json (checkpoint) from the ledger and run directories. python scripts_r011/state_r011.py [NOTE]"""
import os, sys, json, glob, collections
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import budget11 as B
REPO = os.path.dirname(os.path.dirname(HERE))
recs = [json.loads(l) for l in open(B.LEDGER, encoding="utf-8") if l.strip()]
per = collections.defaultdict(float); status = collections.Counter()
for r in recs:
    if r.get("kind") == "END":
        per[r["exp"]] += float(r.get("cpu_s") or 0); status[(r["exp"], r["status"])] += 1
runs = {}
for d in sorted(glob.glob(os.path.join(B.RUNS, "*"))):
    if os.path.isdir(d) and not os.path.basename(d).startswith("_"):
        fs = os.listdir(d)
        runs[os.path.basename(d)] = dict(ok=sum(1 for f in fs if f.endswith(".json") and f.count(".") == 1),
                                         failed=sum(1 for f in fs if ".FAILED." in f), softcap=sum(1 for f in fs if ".SOFTCAP." in f),
                                         killed=sum(1 for f in fs if ".KILLED_CAP." in f))
prev = {}
p = os.path.join(REPO, "R011_EXECUTION_STATE.json")
if os.path.exists(p):
    prev = json.load(open(p, encoding="utf-8"))
st = dict(study="NOUS-JEPA-FOUNDATION-011", branch="research/nous-jepa-f011-recursive-representation", utc=B.utc(),
          budget_cpu_h=B.budget()["total_cpu_h"], spent_cpu_h=round(B.used_s() / 3600, 3), committed_cpu_h=round(B.committed_s() / 3600, 3),
          spent_by_exp_cpu_h={k: round(v / 3600, 3) for k, v in per.items()}, statuses={f"{k[0]}:{k[1]}": v for k, v in status.items()},
          runs=runs, notes=prev.get("notes", []) + ([sys.argv[1]] if len(sys.argv) > 1 else []))
json.dump(st, open(p, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print(json.dumps({k: st[k] for k in ("spent_cpu_h", "committed_cpu_h", "spent_by_exp_cpu_h", "runs")}))
