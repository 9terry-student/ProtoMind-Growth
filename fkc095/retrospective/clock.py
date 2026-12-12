"""The unprojected online_theory equality check includes timing; record every discrepancy."""
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from time import perf_counter,process_time
from zipfile import ZipFile
import sys,gzip,json
from fkc053.verify import need
from fkc046.run import blob
from ..archive import put_atomic
from ..source import ROOT


def diff(a,b,k=()):
    need(type(a)==type(b),"type disagreement")
    if isinstance(a,dict):
        need(a.keys()==b.keys(),"field disagreement")
        for x in a:yield from diff(a[x],b[x],k+(x,))
    elif isinstance(a,list):
        for j,(x,y)in enumerate(zip(a,b,strict=True)):yield from diff(x,y,k+(j,))
    elif a!=b:yield k

def run(c):
    t=process_time();w=perf_counter();scores=json.loads((ROOT/"results"/(c+"_verification.json")).read_bytes())
    groups=[]
    for x in scores["lineages"]:
        s=x["seed"]
        with ZipFile(ROOT/"results"/x["binding"]["name"])as z:
            a,b=(json.loads(gzip.decompress(z.read(f"{s}/{m}.json.gz")))["state"]["online_theory"]for m in "UC")
        items=list(diff(a,b))
        need(all(any("wall" in str(part)for part in k)for k in items),"other than timing")
        groups.append([s,items])
    report={"cohort":c,"differences":groups,"cpu_s":process_time()-t,"wall_s":perf_counter()-w,
            "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    put_atomic(ROOT/"retrospective"/(c+"_clock.json"),blob(report)+b"\n")
    print(c,len(groups),groups[0][1][:1],report["cpu_s"])
if __name__=="__main__":run(sys.argv[1])
