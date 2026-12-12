"""Append only the single latest verified trace to the compact earlier mathematical index."""
import argparse,gzip,json
from hashlib import sha256
from zipfile import ZipFile
from fkc046.run import blob
from fkc053.verify import need
from fkc075.atlas import remember
from .source import ROOT,BASE,PREVIOUS,member,receipt


def plan(c):
    name="PILOT.json" if c=="pilot" else "CONFIRMATORY-DRAFT.json"
    return json.loads((ROOT/"registry"/name).read_bytes())


def path(p,s):
    return ROOT/"results"/f'{p["cohort"]}_{s}_earlier_laws.json.gz'


def read(p,s):
    b=path(p,s).read_bytes()
    if "atlas_sha256" in p:need(sha256(b).hexdigest()==p["atlas_sha256"][str(s)],"different comparison index")
    x=json.loads(gzip.decompress(b))
    need(x["seed"]==s and s in p["seeds"] and x["cohort"]==p["cohort"] and x["boundary"]==p["boundary"]
         and x["source"]==BASE and x["checkpoint_sha256"]==p["source_sha256"][str(s)],"wrong index binding")
    return x


def append(p,s):
    if path(p,s).exists():return read(p,s)
    c=p["cohort"];t=p["boundary"]
    b=(PREVIOUS/"{}_{}_earlier_laws.json.gz".format(c,s)).read_bytes()
    need(sha256(b).hexdigest()==p["prior_index_sha256"][str(s)],"old compact index hash")
    q=json.loads(gzip.decompress(b));f,r,state=receipt(c,s)
    need(q["cohort"]==c and q["seed"]==s and q["boundary"]+4==t==state["period"] and s in p["seeds"],"wrong index or gap")
    fn=f"{s}/shared-P{t}.trace.json.gz"
    with ZipFile(f) as z:tr,h=member(z,r,fn)
    j=str(t)
    need(set(tr["relations"])=={j} and tr["state_digest"]==state["state_digest"] and tr["seed"]==s,"trace seam")
    remember(q["proofs"],q["extra_observations"],t,tr["relations"][j],tr["calls"][j],tr["audit"][j]["cycle"])
    q["compared_trace_members"].append([int(PREVIOUS.parent.name[3:]),fn,h])
    q.update(boundary=t,source=BASE,checkpoint_sha256=p["source_sha256"][str(s)],
             previous_index=p["prior_index_sha256"][str(s)])
    ready=path(p,s).with_suffix(".prepared");buf=blob(q)
    ready.write_bytes(gzip.compress(buf,compresslevel=6,mtime=0))
    need(gzip.decompress(ready.read_bytes())==buf,"failed latest index readback")
    ready.replace(path(p,s))
    return q


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=["pilot","confirmatory"]);x=a.parse_args()
    p=plan(x.cohort)
    for s in p["seeds"]:
        q=append(p,s);print(s,q["boundary"],len(q["proofs"]),len(q["extra_observations"]),flush=True)
