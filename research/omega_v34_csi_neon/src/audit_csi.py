"""Read-only BKU lineage and reproducibility audit."""
import json
from collections import Counter
from zipfile import ZipFile
import numpy as np
from common_csi import BKU, REPO, STUDY, dump, sha
from principle_bku import experiment


def run():
    m=json.loads((BKU/"SHA256_MANIFEST.json").read_bytes())
    counts=Counter()
    for p,r in m["files"].items():
        data=(BKU/p).read_bytes()
        if sha(data)==r["sha256"]:
            counts["exact"]+=1
        elif sha(data.replace(b"\r\n",b"\n"))==r.get("sha256_lf",r["sha256"]):
            counts["git_lf"]+=1
        else:
            raise AssertionError(p)
    for p,r in m["archive_members"].items():
        with ZipFile(BKU/p) as z:
            assert {k:sha(z.read(k)) for k in z.namelist()}==r
            counts[p]=len(r)
            if p=="BKU_SOURCE_INPUTS.zip":
                for name in z.namelist():
                    _,h,loc=name.split("/",2)
                    data=z.read(name)
                    assert sha(data)==h and data.replace(b"\r\n",b"\n")==(
                         REPO/loc).read_bytes().replace(b"\r\n",b"\n"),loc
    with ZipFile(BKU/"BKU_CPU_DEV.zip") as z:
        prior=json.loads(z.read("runs/principle001/raw.json"))
        regional=json.loads(z.read("runs/inquiryRegional002/raw.json"))
    worst=0.
    for old in prior:
        new=experiment(old["root"],old["shared"])
        assert old["chosen_rank"]==new["chosen_rank"]
        for b,g in new["target_curves"].items():
            for rp,rq in zip(old["target_curves"][str(b)],g):
                for name,raw in rq.items():
                    for key,val in raw.items():
                        worst=max(worst,abs(rp[name][key]-val))
    assert worst<1e-10
    x=[r for r in regional if r["mode"]=="Local" and r["policy"]=="Inquiry"]
    report={"manifest":dict(counts),"old_principle_rows":len(prior),"ranks_replayed":len(prior),
            "max_abs_mse_replay":worst,"old_local_inquiry":{"roots":len(x),"average_stop":float(np.mean([r["stop"] for r in x])),
            "consumed":sorted(set(r["observations"] for r in x)),
            "query_path_lengths":sorted(set(len(r["path"]) for r in x))}}
    dump(STUDY/"reports/v33_audit.json",report)
    print(report)


if __name__=="__main__":
    run()
