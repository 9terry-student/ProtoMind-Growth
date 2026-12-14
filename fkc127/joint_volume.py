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
    assert b>=8 and b%4==0 and end in (b,b+8)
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

def authenticate(entry,joint,parent_data):
    pin=entry["reference"]["authority"]
    assert len(parent_data)<=LIMIT and card(parent_data)==pin["raw"]
    b=pin["terminal"]["period"];expected=verify(entry,joint,b)
    start=b'"joint_review":';left=parent_data.index(start+b'{"origin":')+len(start)
    assert parent_data.count(start+b'{"origin":')==1 and parent_data.index(b'"state":{')<left
    parsed=memoryview(parent_data)
    assert card(parsed[left:left+expected["bytes"]])==expected
    r=entry["reference"]["prefix"];a=r["offset"];z=a+r["bytes"]
    assert a==left+len(b'{"origin":'+raw(joint["origin"])+b',"pages":[')
    assert parent_data[z-1]==44 and card(parsed[a:z])==dict(bytes=r["bytes"],sha256=r["sha256"])
    assert card(parsed[z:z+entry["terminal_frame"]["bytes"]])==entry["terminal_frame"]
    return expected

def reduce_volume(entry,cp):
    joint=cp["joint_review"];ref=entry["reference"]
    endpoint=ref["authority"]["terminal"]
    assert cp["config"]["seed"]==endpoint["seed"] and cp["completed_periods"]==endpoint["period"]+8
    full=verify(entry,joint,cp["completed_periods"])
    joint["pages"]=joint["pages"][ref["prefix"]["count"]:]
    assert len(joint["pages"])==3
    joint["archive"]=ref
    return full

def rejoin(entry,parent,cp):
    joint=cp["joint_review"];ref=entry["reference"]
    assert joint.pop("archive")==ref and len(joint["pages"])==3
    assert joint["origin"]==parent["origin"] and parent["seal"]==entry["joint_seal"]
    assert raw(joint["pages"][0])==raw(parent["pages"][-1])
    joint["pages"]=parent["pages"][:-1]+joint["pages"]
    return verify(entry,joint,cp["completed_periods"])
