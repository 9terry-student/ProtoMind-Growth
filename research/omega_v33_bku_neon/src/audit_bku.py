"""Check immutable LUK data and a small live Torch--NumPy correspondence."""
import io
import json
import subprocess
from zipfile import ZipFile

import numpy as np
from common_bku import LUK, REPO, RSL, STUDY, dump, sha


def audit():
    m=json.loads((LUK/"SHA256_MANIFEST.json").read_bytes())
    by_file={}
    for k,v in m["files"].items():
        p=LUK/k
        if p.exists():
            b=p.read_bytes()
            normalized=b.replace(b"\r\n",b"\n")
            mode="exact" if sha(b)==v["sha256"] else "lf" if sha(normalized)==v["sha256"] else "mismatch"
            by_file[k]=mode
        else:
            by_file[k]="absent_in_recovered_patch"
    archives={}
    for k,rows in m.get("archive_members",m.get("archives",{})).items():
        if not (LUK/k).is_file():
            continue
        with ZipFile(LUK/k) as z:
            actual={s:sha(z.read(s)) for s in z.namelist() if not s.endswith("/")}
            same={s:(actual.get(s)==(r["sha256"] if isinstance(r,dict) else r)) for s,r in rows.items()}
            archives[k]={"items":len(actual),"expected":len(rows),"match":sum(same.values()),
                         "missing_or_changed":[s for s,ok in same.items() if not ok]}
    patch=subprocess.check_output(["git","show","HEAD:research/omega_v32_luk_neon/omega_v32_luk_neon.patch"],cwd=REPO)
    assert sha(patch)=="8951cc3bfc7b2c841ba1a002ae681390fac5729d554b770040755830949793b8"
    return {"previous_archived_verification":json.loads((LUK/"reports/verification.json").read_bytes()),
            "patch_sha256_git_blob":sha(patch),"files":by_file,"archives":archives}


def parity():
    import sys
    import torch
    torch.set_num_threads(1)
    sys.path.insert(0,str(RSL/"src"))
    sys.path.insert(0,str(REPO/"research/omega_v30_sfk_neon/src"))
    from core_rsl import StatefulChild
    from nn_np import Adam, Child, train
    from core_sfk import sensory_loss
    from world_luk import make as nmake
    from world_rsl import make as tmake
    output={}
    for kind in ("state","window","trace"):
        n=Child(kind,106001); t=StatefulChild(kind,106001)
        no=Adam(n,.008)
        to=torch.optim.Adam(t.parameters(),lr=.008)
        init=max(float(np.max(np.abs(v-t.state_dict()[k].detach().numpy()))) for k,v in n.p.items())
        forecast=[]; worlds=[]; states=[]
        for b in (1,25,92):
            fam="SFK_integrator_dev"
            ni=nmake(fam,106001,"train",b,8)
            ti=tmake(fam,106001,"train",b,8)
            worlds.append(all(np.array_equal(x,y.numpy()) for x,y in zip(ni[:2],ti[:2])))
            forecast.append(float(np.max(np.abs(n.forward(ni)[0]-t.execute(ti)[0].detach().numpy()))))
            train(n,no,ni,np.float32(0),None,4)
            for _ in range(4):
                to.zero_grad()
                sensory_loss(t.execute(ti)[0],ti[0][:,1:],ti[1]).backward()
                torch.nn.utils.clip_grad_norm_(t.parameters(),2.)
                to.step()
            states.append(max(float(np.max(np.abs(v-t.state_dict()[k].detach().numpy()))) for k,v in n.p.items()))
        output[kind]={"initial_max_abs":init,"worlds_equal":worlds,"forwards_max_abs":max(forecast),
                      "after_12_adam_max_abs":states[-1]}
    return output


if __name__=="__main__":
    a=audit()
    a["local_torch_parity"]=parity()
    dump(STUDY/"reports/v32_audit.json",a)
    print(a["archives"],a["local_torch_parity"])
