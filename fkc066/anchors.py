"""Independently certified FKC-065 roots, read only by the FKC-066 assessor."""
import json
from fkc053.verify import need
from fkc054.run import checksum
from .source import ROOT


def load_bank(p,s,source):
    f=ROOT.parent/"fkc065/results"/f"{p['cohort']}_verification.json"
    h=checksum(f); z=json.loads(f.read_bytes())
    need(p.get("fkc065_anchors_sha256",h)==h and z["status"]=="PASSED" and z["complete"] and z["cohort"]==p["cohort"],
         "incorrect original grounded-anchor verification")
    r,=(x for x in z["lineages"] if x["seed"]==s)
    need(r["verified_end"]==source["end_period"]==p["boundary"] and r["end_state_digest"]==source["state_digest"],
         "anchor bank does not refer to the exact inherited native state")
    cs=r["detached"]["certificates"]
    need(len(cs)==r["detached"]["scope"]["certified_grounded_anticipation_schemas"],"truncated grounded anchors")
    return cs,h
