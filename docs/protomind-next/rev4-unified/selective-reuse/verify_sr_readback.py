"""Reassemble downloaded parts and verify saved selective-use evidence."""
import argparse
from hashlib import file_digest
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np


def sha(path):
    with path.open("rb") as f:
        return file_digest(f,"sha256").hexdigest()


def materialize(folder, manifest):
    items=json.loads((folder/manifest).read_bytes())
    for item in items:
        full=folder/item["file"]
        with full.open("xb") as out:
            for part in item["parts"]:
                p=folder/part["file"]
                assert p.stat().st_size==part["bytes"] and sha(p)==part["sha256"]
                with p.open("rb") as f:
                    while chunk:=f.read(1<<20): out.write(chunk)
        assert full.stat().st_size==item["bytes"] and sha(full)==item["sha256"]
    return items


def array_audit(path, report):
    T=np.array([2,4,4,6,4])/20
    v_shape=(8,2,3,3,5,16,32)
    rank=(8,2,2,3,16)
    J=set(report["report"])
    names={"selector_group","selector_accepted","e2","weights"} | {
        f"{m}__{k}" for m in J for k in ("score","prediction","residual","choices","regrets","correct","truth","pair_match","pair_eligible")}
    with np.load(path,allow_pickle=False) as z:
        assert len(z.files)==len(names)==139 and set(z.files)==names
        assert z["selector_group"].shape==z["selector_accepted"].shape==(8,2,3,5,16,32)
        assert z["e2"].shape==z["weights"].shape==v_shape
        assert np.all(z["weights"]>=0) and np.all(z["e2"]>=0)
        assert all(np.isfinite(z[k]).all() for k in z.files)
        for m in J:
            q=report["report"][m]
            val=lambda k:z[m+"__"+k]
            for k in ("score","prediction","residual"): assert val(k).shape==v_shape and val(k).dtype==np.float64
            for k in ("choices","regrets","correct","truth"): assert val(k).shape==rank
            for k in ("pair_match","pair_eligible"): assert val(k).shape==(*rank,3) and val(k).dtype==bool
            assert np.array_equal(val("choices")==val("truth"),val("correct"))
            assert np.all(val("regrets")>=0)
            assert np.allclose(q["rank"]["regret"],val("regrets").mean(),atol=1e-15,rtol=0)
            assert q["rank"]["accuracy"]==val("correct").mean()
            for split,sl in (("All",slice(None)),("In-Support",slice(None,None,2)),("OOD",slice(1,None,2))):
                res=np.einsum("t,...tlp->...lp",T,val("residual"))[...,sl].mean((-2,-1))
                assert np.allclose(res,q["score"][split]["root_cell_residual"],atol=1e-14,rtol=0)
    return dict(verified_arrays=len(names),methods_verified=len(J),rank_residual_reductions_match=True)


def main():
    p=argparse.ArgumentParser()
    for n in ("folder","report","out"): p.add_argument(n,type=Path)
    p.add_argument("--original-manifest",type=Path,required=True)
    a=p.parse_args()
    manifest="SR_SPLIT_MANIFEST.json"
    assert sha(a.folder/manifest)==sha(a.original_manifest)
    inputs=materialize(a.folder,manifest)
    with ZipFile(a.folder/"R006_LEVEL_DIAG_RESULTS.zip") as z:
        m=json.loads(z.read("RESULTS_MANIFEST.json"))
        assert len(m)==53 and set(z.namelist())==set(m)|{"RESULTS_MANIFEST.json"}
        for name,rec in m.items():
            assert z.getinfo(name).file_size==rec["bytes"]
            with z.open(name) as f:
                assert file_digest(f,"sha256").hexdigest()==rec["sha256"]
    output=dict(downloaded_parts_verified=inputs,manifest_sha256=sha(a.folder/manifest),
                original_53_entries_verified=True,
                arrays=array_audit(a.folder/"SR_DEV_ARRAYS.npz",json.loads(a.report.read_bytes())))
    a.out.write_text(json.dumps(output,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
