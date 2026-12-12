"""Exact prior evidence projection at archive decoding, avoiding excessive concurrent heap use.

Every unchanged upstream member reader still authenticates the same source bytes. Only fields
not read by the locked detached history assay are discarded; current native logs are untouched.
"""
from functools import lru_cache
from types import FunctionType
import json

from fkc055.coverage import rebind
from .source import histories

INPUT_KEYS=("carried_in_keys","active_out_keys","dormant_out_keys","expansion_input_keys")
HISTORY_FUNCTIONS={"previous_science","histories","receipts","member","raw","data"}


def project(x):
    if set(x)=={"relations","calls","audit"}:
        return x
    relations={}; calls={}; audit={}
    for t,r in x["relations"].items():
        relations[t]={"events":[{k:row[k] for k in ("child","lane","source")} for row in r["events"]]}
        if q:=x["calls"].get(t):calls[t]={"raw":list(q["raw"])}
        if q:=x["audit"].get(t,{}).get("cycle"):
            audit[t]={"cycle":{k:q[k] for k in INPUT_KEYS}}
    return {"relations":relations,"calls":calls,"audit":audit}


class CheckedJSON:
    @staticmethod
    def loads(*a,**k):
        d=json.loads(*a,**k)
        if type(d) is dict and {"relations","calls","audit","state_digest"}<=set(d):
            return project(d)
        return d

    def __getattr__(self,n):
        return getattr(json,n)


@lru_cache(maxsize=64)
def bind_archive_history(fn):
    apply={"json":CheckedJSON()}
    for k in fn.__code__.co_names:
        f=fn.__globals__.get(k)
        if (isinstance(f,FunctionType) and f.__name__ in HISTORY_FUNCTIONS
                and f.__module__.endswith(".source") and f is not fn):
            apply[k]=bind_archive_history(f)
    return rebind(fn,**apply)


def before(p,s):
    raw=bind_archive_history(histories)(p,s)
    if any(set(x)!={"relations","calls","audit"} for x in raw):
        raise ValueError("expected only exact projected native trace ancestry")
    return raw
