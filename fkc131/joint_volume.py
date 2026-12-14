"""Byte-preserving storage only. Never imported by a candidate module.
The complete parent is read by the wrapper before launch. Reduction occurs
only after the terminal semantic digest and normal signed checkpoint exist.
"""
from hashlib import sha256
import json

SCHEMA="pure-sk/joint-history-candidate/1"
LIMIT=268435456

def raw(v):
    return json.dumps(v,sort_keys=True,separators=(",",":"),allow_nan=False).encode()

def card(b):
    return dict(bytes=len(b),sha256=sha256(b).hexdigest())

def verify(entry,joint,end):
    # Stream canonical pages; check the complete logical object and prefix.
    ref=entry["reference"];authority=ref["authority"];pre=ref["prefix"]
    assert card(raw(ref))==entry["pin"] and entry["pin"]["bytes"]<65536
    assert ref["type"]=="joint-pages.JREF1" and authority["stage"]==126 and authority["arm"]=="D"
    terminal=authority["terminal"];b=terminal["period"];seed=terminal["seed"]
    assert b>=8 and b%4==0 and end in (b,b+8,b+16,b+24,b+32,b+40)
    assert set(joint)=={"schema","origin","pages","routing","seal","state","tip"}
    assert pre["count"]==b//4-1 and pre["through"]==b-4
    origin=dict(kind="FRESH",prior_projection=[],period=0,seed=seed)
    assert joint["origin"]==origin and joint["schema"]==SCHEMA
    tip=card(raw([SCHEMA,origin]))["sha256"]
    pages=joint["pages"];assert len(pages)==end//4
    start=b'{"origin":'+raw(origin)+b',"pages":['
    sha=sha256(start);length=len(start);partial=sha256();count=0
    for i,page in enumerate(pages):
        assert page["period"]==4*i+4 and page["previous"]==tip
        data=raw(page);pin=card(data);tip=pin["sha256"]
        assert data.startswith(b'{"assessment":')
        sha.update(data);length+=len(data)
        if i+1<len(pages):sha.update(b",");length+=1
        if i<pre["count"]:
            partial.update(data);partial.update(b",");count+=len(data)+1
        if i==pre["count"]:
            assert partial.hexdigest()==pre["sha256"] and count==pre["bytes"]
            assert pin==entry["terminal_frame"] and tip==terminal["formation_head"]
        if end>=b+32 and pre["count"]<=i<pre["count"]+9:
            assert pin==entry["previous"]["frames"][i-pre["count"]]
        assert length<=LIMIT
    assert tip==joint["tip"]
    middle=b'],"routing":'+raw(joint["routing"])+b',"schema":'+raw(SCHEMA)
    close=b',"state":'+raw(joint["state"])+b',"tip":'+raw(tip)+b'}'
    sha.update(middle)
    body=sha.copy();body.update(close)
    assert joint["seal"]==body.hexdigest()
    seal=b',"seal":'+raw(joint["seal"])
    sha.update(seal);sha.update(close)
    length+=len(middle)+len(seal)+len(close)
    assert 0<length<=LIMIT
    if b==end:
        assert entry["joint_bytes"]==length and entry["joint_seal"]==joint["seal"]
    return dict(bytes=length,sha256=sha.hexdigest())

def rejoin_input(entry,parent,cp):
    # The prior D and both authorities have been byte-pinned before this call.
    joint=cp["joint_review"];ref=entry["reference"];old=entry["previous"]
    assert joint.pop("archive")==ref and len(joint["pages"])==9
    assert joint["origin"]==parent["origin"] and parent["seal"]==entry["joint_seal"]
    assert old["prefix_sha256"]==ref["prefix"]["sha256"] and old["prior_pin"]==entry["pin"]
    assert old["begin"]==ref["authority"]["terminal"]["period"]+24 and cp["completed_periods"]==old["end"]==old["begin"]+8
    assert old["tip"]==joint["tip"] and joint["seal"]==old["seal"]
    assert old["prior_pages"]==ref["prefix"]["count"]==len(parent["pages"])-1
    assert raw(joint["pages"][0])==raw(parent["pages"][-1])
    joint["pages"]=parent["pages"][:-1]+joint["pages"]
    actual=verify(entry,joint,cp["completed_periods"])
    assert actual==old["full"]
    return actual

def reduce_volume(entry,cp):
    joint=cp["joint_review"];ref=entry["reference"]
    endpoint=ref["authority"]["terminal"]
    assert cp["config"]["seed"]==endpoint["seed"] and cp["completed_periods"]==endpoint["period"]+40
    full=verify(entry,joint,cp["completed_periods"])
    joint["pages"]=joint["pages"][ref["prefix"]["count"]:]
    assert len(joint["pages"])==11 and len(entry["previous"]["frames"])==9
    joint["archive"]=ref
    return full

def rejoin(entry,parent,cp):
    # Never let an access shortcut or an earlier frame replace the full state.
    joint=cp["joint_review"];ref=entry["reference"];old=entry["previous"]
    assert joint.pop("archive")==ref and len(joint["pages"])==11
    assert cp["completed_periods"]==old["end"]+8
    assert joint["origin"]==parent["origin"] and parent["seal"]==old["seal"]
    assert len(parent["pages"])==ref["prefix"]["count"]+9
    for a,b in zip(parent["pages"][-9:],joint["pages"][:9]):
        assert raw(a)==raw(b)
    joint["pages"]=parent["pages"][:-9]+joint["pages"]
    return verify(entry,joint,cp["completed_periods"])
