"""A one-time compact index of observed *mathematics*, not a historical experiment replay.

For a negative one-law claim the comparison set must cover all old proof keys,
not just the active and dormant subsets. Load the authenticated first-use records
of this actual lineage, never its sibling arms. Later work can extend the index
with only new records. This module is not imported by the learner.
"""
import argparse,gzip,json,re
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile
from fkc046.run import blob
from fkc053.verify import need
from .source import ROOT,BASE

BOXES=("carried_in_keys","expansion_input_keys","active_out_keys","dormant_out_keys")


def plan(c):
    fn="PILOT.json" if c=="pilot" else "CONFIRMATORY-DRAFT.json"
    return json.loads((ROOT/"registry"/fn).read_bytes())


def destination(p,s):
    return ROOT/"results"/f'{p["cohort"]}_{s}_earlier_laws.json.gz'


def material(c,s,n):
    base=ROOT.parent/f"fkc{n:03}/results"
    name=f"{c}_archive_receipts.json"
    if c=="pilot" and n<=57:name="pilot_archive_receipt.json" if n==54 else "pilot_archive.json"
    records=json.loads((base/name).read_bytes())
    if isinstance(records,dict):records=[records]
    r,=(x for x in records if s in x.get("seeds",[x.get("seed")]))
    filename=r["zip"] if n==54 else r["name"]
    members=r["entries"] if n==54 else r["members"]
    pattern="(prefix|relational)" if n==54 else "(native/shared)" if n==58 else "(shared)"
    ceiling=10**6
    if n==56:
        reg=ROOT.parent/"fkc057/registry"/(c.upper()+".json")
        ceiling=json.loads(reg.read_bytes())["anchor"][str(s)]
    selected=[]
    for key,h in members.items():
        m=re.fullmatch(rf"{s}/"+pattern+r"-P(\d+)\.trace\.json\.gz",key)
        if m and int(m[2])<=ceiling:selected.append((int(m[2]),key,h))
    need(selected,"missing earlier proof source")
    with ZipFile(base/filename) as z:
        for t,key,h in sorted(selected):
            b=z.read(key)
            need(sha256(b).hexdigest()==h,"different source for scientific comparison")
            yield key,h,json.loads(gzip.decompress(b))


def remember(known,observations,t,rel,call,cy):
    for e in rel["events"]:
        known.setdefault(e["child"],[t,e["lane"],e["source"]])
    if call:
        for k in call["raw"]:
            if k not in known:observations.setdefault(k,[t,"raw","observed"])
    if cy:
        for box in BOXES:
            for k in cy[box]:
                if k not in known:observations.setdefault(k,[t,"inventory",box])


def seal(p,s):
    need(p["parent"]==BASE and s in p["seeds"],"unregistered ancestry")
    fn=destination(p,s)
    if fn.exists():return read(p,s)
    proofs={};observed={};records=[];last=0
    for n in range(54,75):
        for origin,sha,tr in material(p["cohort"],s,n):
            records.append([n,origin,sha])
            for j in sorted(tr["relations"],key=int):
                t=int(j);need(t==last+4,"gap or sibling arm in earlier proof ledger")
                remember(proofs,observed,t,tr["relations"][j],tr["calls"].get(j),tr["audit"].get(j,{}).get("cycle"))
                last=t
            del tr
    need(last==p["boundary"],"historical frame did not end at the seam")
    payload={"seed":s,"cohort":p["cohort"],"boundary":last,"checkpoint_sha256":p["source_sha256"][str(s)],
             "source":BASE,"proofs":proofs,"extra_observations":observed,"compared_trace_members":records}
    buf=blob(payload);path=fn.with_suffix(".prepared")
    path.write_bytes(gzip.compress(buf,compresslevel=6,mtime=0))
    need(gzip.decompress(path.read_bytes())==buf,"failed atlas readback")
    path.replace(fn)
    return payload


def read(p,s):
    fn=destination(p,s);data=fn.read_bytes()
    if "atlas_sha256" in p:
        need(sha256(data).hexdigest()==p["atlas_sha256"][str(s)],"changed earlier law index")
    x=json.loads(gzip.decompress(data))
    need(x["seed"]==s and x["cohort"]==p["cohort"] and x["boundary"]==p["boundary"] and x["source"]==BASE
         and x["checkpoint_sha256"]==p["source_sha256"][str(s)],"incorrect prior scientific evidence")
    return x


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__);a.add_argument("cohort",choices=["pilot","confirmatory"])
    a.add_argument("seeds",type=int,nargs="*");args=a.parse_args();p=plan(args.cohort)
    for seed in args.seeds or p["seeds"]:
        doc=seal(p,seed);print(seed,doc["boundary"],len(doc["proofs"]),len(doc["extra_observations"]),
                               len(doc["compared_trace_members"]),destination(p,seed).stat().st_size,flush=True)
