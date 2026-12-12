"""Exploratory: following the distinct ordinary results in the suffix of matched episodes."""
import gzip,json
from hashlib import sha256
from time import process_time,perf_counter
from pathlib import Path
from zipfile import ZipFile
from fkc098.archive import put_atomic
from fkc046.run import blob
from fkc053.verify import need

if __name__=="__main__":
    start=process_time();wall=perf_counter()
    folder=Path(__file__).resolve().parent
    evidence=(folder/"confirmatory_92143_values.json").read_bytes()
    doc=json.loads(evidence)
    raw=folder.parent/"results"/"confirmatory_92143.zip"
    need(sha256(raw.read_bytes()).hexdigest()==doc["hashes"]["original"],"changed input")
    with ZipFile(raw)as z:
        cp=json.loads(gzip.decompress(z.read("92143/P.json.gz")))["state"]
    rows=cp["app_cache"];cases=[]
    for track in doc["facts"]:
        for e in track["earlier_operand_rows"]:
            if (e.get("pre_mate") or not e.get("born_here") or e["verification"]!="CHECKED"
                 or any(n is not None for n in e.get("controls",{}).values())):continue
            j=e["row"];u,v,value=rows[j]
            need([u,v,value]==e["application"] and track["value"]in (u,v)
                 and track["pair"][1]<j<track["free_cut"],"not a suffix observation")
            cases.append(dict(row=j,application=rows[j],last_mate=track["pair"][1],
                              observed_operand_rows=[k for k,r in enumerate(rows)if value in r[:2]]))
    put_atomic(folder/"episode_suffix_92143.json",blob({"prior_evidence":sha256(evidence).hexdigest(),
       "source":doc["hashes"]["original"],"interval":len(rows),"rows":cases,
       "cpu_s":process_time()-start,"wall_s":perf_counter()-wall})+b"\n")
    print(cases)
