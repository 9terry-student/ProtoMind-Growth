"""Use the original SRI representation engine under a new frozen DEV registry."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
import time

from common_aci import SPEC, SRI, STUDY, dump, holm, np, paired, sha
import repr_sri


def job(payload):
    stage, f, r, out = payload
    original = repr_sri.check_root
    def check(given_stage, root):
        if given_stage != stage or not 112601<=root<=112620:
            raise ValueError("outside representation DEV contract")
        if any(a<=root<=b for a,b in [*SPEC["inherited_sealed"],SPEC["roots"]["sealed"]]):
            raise ValueError("sealed root")
    try:
        repr_sri.check_root=check
        return repr_sri.job(stage,f,r,out)
    finally:
        repr_sri.check_root=original


if __name__=="__main__":
    contract=STUDY/"REPRESENTATION_FOLLOWUP_CONTRACT.json"
    spec=json.loads(contract.read_bytes())
    assert spec["roots"] == [112601,112620]
    out=STUDY/"runs"/spec["id"]
    out.mkdir(exist_ok=False)
    files=[contract, *sorted((SRI/"src").glob("*.py")), STUDY/"src"/"representation_followup.py"]
    dump(out/"provenance.json",{"numpy":np.__version__,"platform":sys.platform,"roots":spec["roots"],
                               "sha256":{p.name:sha(p) for p in files}})
    jobs=[("aciRepDEV",f,r,out) for f in spec["families"] for r in range(112601,112621)]
    t=time.perf_counter()
    errors=[]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for payload,future in zip(jobs,[ex.submit(job,p) for p in jobs]):
            try:
                future.result()
            except Exception as exc:
                errors.append([payload[1],payload[2],repr(exc)])
    dump(out/"completion.json",{"jobs":len(jobs),"errors":errors,"wall":time.perf_counter()-t})
    if errors:
        raise RuntimeError(errors[:3])
    tests, means, roots = {}, {}, {}
    for family in spec["families"]:
        roots[family]={}
        for path in sorted(out.glob(f"{family}__*.json")):
            row=json.loads(path.read_bytes())
            assert sha(path.with_suffix(".npz"))==row["checkpoint"]["sha256"]
            cells=[t["shots"]["8"] for t in row["assay"]]
            roots[family][row["root"]]={arm:float(np.mean([c[arm]["intervention"] for c in cells])) for arm in cells[0]}
        value=list(roots[family].values())
        means[family]={k:float(np.mean([v[k] for v in value])) for k in value[0]}
        for a in ("fixed_dir","random_dir","pooled_dir","krr","direct_ev","random_full"):
            chosen="learned_full" if a=="random_full" else "learned_dir"
            tests[f"{family}/{a}"]=paired({r:v[a]-v[chosen] for r,v in roots[family].items()})
    holm([v for k,v in tests.items() if k.endswith(("fixed_dir","random_dir"))])
    dump(STUDY/"reports"/f"{spec['id']}_summary.json",{"tests":tests,"means":means,"roots":roots})
    for k,v in tests.items():
        print(k,v["mean"],v.get("holm"),flush=True)
