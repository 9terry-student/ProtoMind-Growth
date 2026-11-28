"""Verify protected roots, receipts, row matching and frozen intervention witnesses."""
from pathlib import Path
import json

from common_aci import REPO, STUDY, SPEC, dump, np, roots, sha
from world_aci import dictionary


def main():
    sealed=[*SPEC["inherited_sealed"],SPEC["roots"]["sealed"]]
    for stage in ("calibration","exploration","replication","inquiry"):
        assert all(not a<=r<=b for r in roots(stage) for a,b in sealed)
    files=[]
    frozen=0
    n=0
    mismatches=[]
    restamps={}
    for folder in sorted((STUDY/"runs").iterdir()):
        prov=json.loads((folder/"provenance.json").read_bytes())
        for item, hashed in prov["sha256"].items():
            p=(REPO/item) if "/" in item else next(iter((STUDY/"src").glob(item)),
                  next(iter(STUDY.glob(item)),next(iter(REPO.glob("research/omega_v35_sri_neon/src/"+item)),None)))
            if not p or not p.exists() or sha(p)!=hashed:
                mismatches.append([folder.name,item,hashed,sha(p) if p and p.exists() else None])
        for path in folder.glob("*__*.json"):
            rec=json.loads(path.read_bytes())
            assert all(not a<=rec["root"]<=b for a,b in sealed)
            ck=path.with_suffix(".npz")
            expected=rec.get("checkpoint_sha256",rec.get("checkpoint",{}).get("sha256"))
            if expected:
                assert sha(ck)==expected
                n+=1
            if "Context" in folder.name:
                with np.load(ck,allow_pickle=False) as cp:
                    for a,m in rec["arms"].items():
                        assert m["accounting"]["training_rows"]==len(cp["raw"])==rec["n"]
                        if a=="Reinvest":
                            continue
                        memory=cp[f"{a}/memory_beta"]
                        for item in m["archive"]:
                            t=item["first"]//8
                            x=dictionary(cp["intervention_x"][t])
                            y=cp["intervention_y"][t]
                            p=np.clip(x@memory[item["identity"]],-1,1)
                            assert abs(float(np.mean((y-p)**2))-item["witness_anchor_mse"])<=2e-15
                            frozen+=1
            files.append(str(path.relative_to(STUDY)))
    dump(STUDY/"reports/verification_aci.json",
         {"all_sealed_excluded":True,"checkpoint_hashes_verified":n,
          "frozen_function_witnesses_recomputed":frozen,"lives":len(files),
          "provenance_hash_mismatches":mismatches})
    assert not mismatches,mismatches
    print(n,frozen,len(files))


if __name__=="__main__":
    main()
