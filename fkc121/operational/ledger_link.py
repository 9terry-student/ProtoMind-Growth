"""A native direct predecessor reference, not a partial historical object."""
from .formation import canonical,checksum,exact
from hashlib import sha256

KIND="prior-inquiry.v1"
MAXIMUM=1<<28

def reference(old):
    # Caller presents an authenticated, self-contained predecessor record.
    exact(type(old) is dict and "header" in old and "seal"in old and "tip"in old,
          "wrong inquiry origin")
    exact(all(type(old[k])is str and len(old[k])==64 and int(old[k],16)>=0 for k in ("seal","tip")),
          "invalid inquiry signature")
    exact(checksum({k:v for k,v in old.items()if k!="seal"})==old["seal"],"unsigned parent inquiry")
    payload=canonical(old)
    exact(0<len(payload)<=MAXIMUM,"parent authority out of bounds")
    return dict(type=KIND,bytes=len(payload),sha256=sha256(payload).hexdigest(),seal=old["seal"],tip=old["tip"])

def frontier(old):
    # Only the fields used by the next period's acquired-version accounting.
    # A projection for computation, never a stand-in for the predecessor.
    r=old["pages"][-1]["review"]
    exact(r["period"]==old["pages"][-1]["period"],"wrong entering review")
    return {"period":r["period"],"through":r["through"],"procedures":{
      str(f):{"learner":{k:obj["learner"][k]for k in ("n","code","guard")}}
      for f,obj in r["procedures"].items() if obj["learner"]}}
