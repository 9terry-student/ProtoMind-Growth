"""R008 lineage records: every admitted CORE_GENERATED tree with generation >= 1 (it has admitted-tree parents), per
experiment / arm / life, from runs_r008/<EXP>/*.json 'lineage'. Writes analysis_r008/R008_LINEAGE_RECORDS.json.
Counts are descriptive; generation and parents are Core-side; 'formed' roles are EVALUATOR_ONLY and not joined here."""
import collections, glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
out = dict(study="NOUS-JEPA-FOUNDATION-008", provenance="CORE_GENERATED (lineage); counts descriptive", by_arm={}, chains=[])
for f in sorted(glob.glob(os.path.join(ROOT, "runs_r008", "E*", "*.json"))):
    if f.endswith(".FAILED.json") or "FAILED" in f:
        continue
    d = json.load(open(f, encoding="utf-8")); r = d.get("result", {})
    lin = r.get("lineage")
    if not isinstance(lin, list):
        continue
    exp = os.path.basename(os.path.dirname(f)); jid = d["job"]["id"]
    arm = exp + ":" + "_".join(jid.split("_")[2:] if exp in ("E1", "E8") else jid.split("_")[1:2] + jid.split("_")[3:])
    adm = [x for x in lin if x.get("live_since") is not None]
    gh = collections.Counter(int(x.get("gen", 0)) for x in adm)
    a = out["by_arm"].setdefault(arm, dict(lives=0, admitted=0, gen_hist=collections.Counter(), lives_with_gen2=0))
    a["lives"] += 1; a["admitted"] += len(adm); a["gen_hist"].update(gh); a["lives_with_gen2"] += int(any(g >= 2 for g in gh))
    for x in adm:
        if int(x.get("gen", 0)) >= 2:
            out["chains"].append(dict(job=jid, sig=x["sig"], gen=x["gen"], depth=x.get("depth"), born=x.get("born"),
                                      live_since=x.get("live_since"), state=x.get("state"), parents=x.get("parents")))
for a in out["by_arm"].values():
    a["gen_hist"] = {str(k): v for k, v in sorted(a["gen_hist"].items())}
json.dump(out, open(os.path.join(ROOT, "analysis_r008", "R008_LINEAGE_RECORDS.json"), "w", encoding="utf-8", newline="\n"), ensure_ascii=False, indent=1)
for k, a in sorted(out["by_arm"].items()):
    print(k, a["lives"], a["admitted"], a["gen_hist"], "gen2+ lives", a["lives_with_gen2"])
print("gen>=2 admitted items:", len(out["chains"]))
