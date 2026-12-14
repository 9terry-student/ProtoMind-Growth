"""A pre-resolution readout of an actual native shorter route.

Only pre-existing lookup addresses and previously fitted empirical calculations.
The native engine alone resolves this contact. This module is never a solver.
"""
from .formation import exact,checksum
from .transduction import apply,locate,token

VIEWS=("learner","single","early","unguarded","previous","initial")

def source(kind,current,previous,initial,f):
    if kind=="previous":return previous.get(f,{}).get("learner")
    if kind=="initial":return initial.get(f,{}).get("learner")
    return current.get(f,{}).get(kind)

def predict(pair,record,current,previous,initial,valid,encode,cost):
    f,x=pair
    material=record(x)
    out={}
    for name in VIEWS:
        cost["bridge_opportunities"]+=1
        m=source(name,current,previous,initial,f)
        if not m:
            out[name]=dict(status="NO_PROCEDURE",answer=None,model=None)
            continue
        # Sign version and ordered generating evidence, with the exact fitted
        # example/support ledger retained in the separately bound review.
        guard=m.get("guard")
        identity=checksum([m["code"],guard,m["pair"]])
        item=dict(model=identity,pair=m["pair"],answer=None)
        out[name]=item
        if guard:
            cost["bridge_tests"]+=1
            if token(locate(material,guard[0]))!=guard[1]:
                item["status"]="GUARD"
                continue
        cost["bridge_models"]+=1
        cost["bridge_program_units"]+=m["n"]
        pred=apply(m["code"],material)
        if pred is None:item["status"]="MISSING"
        elif not valid(pred):item["status"]="BOUNDS"
        else:item.update(answer=encode(pred),status="EMIT")
    return out

def address(tree,tools,table,rows,root,cost):
    # Inspect only already recorded child paths. Never call an unknown pair.
    # A known no-result child is still an unavailable address.
    trail=[]
    def find(z,path):
        if type(z)is int:
            exact(0<=z<len(tools),"unknown native reference")
            return tools[z]
        left=find(z[0],path+"0")
        if left is None:return None
        right=find(z[1],path+"1")
        if right is None:return None
        key=left,right;row=rows.get(key)
        cost["bridge_cache_checks"]+=1
        y=table[key]if row is not None else None
        trail.append([path,left,right,row,y])
        return y
    pair=None
    if type(tree)is int:
        exact(0<=tree<len(tools),"unknown leaf")
        state="LEAF"
    else:
        f=find(tree[0],"0")
        x=find(tree[1],"1")if f is not None else None
        if x is None:state="CHILD_UNAVAILABLE"
        else:
            pair=f,x
            cost["bridge_cache_checks"]+=1
            if pair==tuple(root):state="SAME"
            elif pair not in rows:state="OPEN"
            elif table[pair]is None:state="KNOWN_STOP"
            else:state="KNOWN"
    return state,pair,trail
