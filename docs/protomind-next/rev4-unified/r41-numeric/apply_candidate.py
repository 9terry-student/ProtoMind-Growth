"""Materialize a candidate as a new directory from the archived review ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
from zipfile import ZipFile

SOURCE_SHA = "674acf7fff81f6b6140fe45a8517f0f3f1240bf015dbb2a9bab9058e9732d683"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def edit(path, changes):
    text = path.read_text(encoding="utf-8")
    for old,new in changes:
        assert text.count(old)==1,(path,old)
        text=text.replace(old,new)
    path.write_bytes(text.encode())


def main():
    a=argparse.ArgumentParser()
    a.add_argument("review_zip",type=Path)
    a.add_argument("out",type=Path)
    p=a.parse_args()
    assert sha(p.review_zip)==SOURCE_SHA
    p.out.mkdir(parents=True,exist_ok=False)
    with ZipFile(p.review_zip) as z:
        for n in z.namelist():
            if not n.startswith("src/") or n.endswith("/"):
                continue
            dst=p.out/n.removeprefix("src/")
            dst.parent.mkdir(parents=True,exist_ok=True)
            dst.write_bytes(z.read(n))
    o=p.out
    mf=o/"SOURCE_MANIFEST.json"
    manifest=json.loads(mf.read_bytes())
    assert all(sha(o/n)==h for n,h in manifest["files"].items())
    shutil.copyfile(Path(__file__).with_name("stable_k1.py"),o/"stable_k1.py")
    edit(o/"unified.py",[
        ("from torch import nn\n","from torch import nn\nfrom stable_k1 import make_unified_k1\n"),
        ("self.k1 = old_make(K1,torch.float64) if has_k1 else None",
         "self.k1 = make_unified_k1() if has_k1 else None")])
    edit(o/"eval_r41.py",[(", resource, ",", ")])
    model_sha=sha(o/"unified.py")
    edit(o/"run_r41.py",[
        (", resource, ",", "),
        ("import numpy as np, scipy, torch\n","import numpy as np, scipy, torch\ntry:\n import resource\nexcept ImportError:\n resource=None  # Optional accounting on platforms without getrusage.\n"),
        ("MODEL_SHA='417ee1b47ffe167ef9c39be76b5835b76055fa896beca606f7bc038418ce0cc3'",
         "MODEL_SHA='"+model_sha+"'"),
        ("peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss",
         "peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource is not None else None"),
        ("js(out/'worker_exits.json',exits);collect(out,cfg,jobs)",
         """js(out/'worker_exits.json',exits);result=collect(out,cfg,jobs)
  if any(exits) or result['status'] not in ('CANARY_COMPLETE_NO_SCIENCE','R41_JOINT_PASS_READY_FOR_R42'):
   raise SystemExit(2)""")])
    manifest["files"]["stable_k1.py"]=""
    for n in manifest["files"]:
        manifest["files"][n]=sha(o/n)
    mf.write_bytes((json.dumps(manifest,indent=2,sort_keys=True)+"\n").encode())
    print("Candidate source manifest",sha(mf))


if __name__=="__main__":
    main()
