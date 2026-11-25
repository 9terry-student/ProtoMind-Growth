"""Analyze actual published H013 readbacks and the local dynamic-structure record."""
import gzip
import json
from pathlib import Path
from statistics import mean
from wdg_c10.custody import H_HEAD,blob,h,save
from wdg01a.common import check

HERE=Path(__file__).resolve().parent


def h013():
    file="p18_discovery_core_h013/EVIDENCE_CROSSOVER_RESULTS.json"
    raw=blob(H_HEAD,file)
    rows=json.loads(raw)["worlds"]
    contrast={}
    a,b="CORE_REVISION","GENERAL_REVISION"
    for name in ("crossover","matched_cpu"):
        records=[]
        for row in rows:
            arm=row[name]
            def score(src,model):
                return arm[src][model]["mse"]
            core,generic,random="E_CORE","E_ENSEMBLE","E_RANDOM"
            records.append({
                "root":row["seed"],"family":row["family"],
                "evidence_core_vs_generic_general":score(core,b)-score(generic,b),
                "evidence_core_vs_random_general":score(core,b)-score(random,b),
                "same_evidence_receiver":mean(score(x,a)-score(x,b) for x in arm),
                "generic_vs_core_interaction":(score(core,a)-score(generic,a))-(score(core,b)-score(generic,b)),
                "same_sha_per_source":sum(z[a]["evidence_sha256"]==z[b]["evidence_sha256"] for z in arm.values()),
            })
        keys=("evidence_core_vs_generic_general","evidence_core_vs_random_general","same_evidence_receiver","generic_vs_core_interaction")
        contrast[name]={"roots":len({r["root"] for r in records}),
                        "paired_means":{k:mean(r[k] for r in records) for k in keys},"records":records}
    return {"commit":H_HEAD,"source_file":file,"source_file_sha256":h(raw),"effects":contrast,
            "fresh_native_execution":"NOT_EXECUTED","analysis_scope":"retrospective restatement of original roots under CPU ceilings"}


def dynamic():
    E=HERE/"evidence"
    raw=(E/"structure_primary.json.gz").read_bytes()
    rows=json.loads(gzip.decompress(raw))
    first={"structure":{}}
    trace={}
    for r in rows:
        z=r["result"]
        state=json.loads(gzip.decompress((E/f"structure_states/primary_{r['root']}.json.gz").read_bytes()))
        st=z["rounds"]
        admitted=[node["epoch"] for node in state["bank"]]
        check(admitted==sorted(set(admitted)),"archive epochs")
        carry=st[-1]["trace"]["arms"]["bank"]["used_prior_ids"]
        parents=[state["bank"][i] for i in carry]
        if any(n["epoch"]==2 and n["parents"] for n in parents):
            first["structure"].setdefault(z["kind"],0)
            first["structure"][z["kind"]]+=1
        trace[r["root"]]={"kind":z["kind"],"admitted_epochs":admitted,"D_ref_ids":carry,
                         "D_ref_hashes":[n["sha"] for n in parents],
                         "D_regret":st[-1]["scores"]["bank"]["regret"],
                         "new_structure_D":st[-1]["trace"]["arms"]["bank"]["approved"]}
    return {"source_sha256":h(raw),"D_reuses_composed_C":first["structure"],"genealogy":trace}


if __name__=="__main__":
    save("h013_reanalysis.json",h013())
    save("structure_lineage.json",dynamic())
