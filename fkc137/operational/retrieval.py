"""Access already seen callable identities from ordinary paid stack operations.

This file can read the actor's own chronological table, learned models and live
stack. It never evaluates a candidate, specifies a test argument or invents a
name. A route ends at the head, before any subsequent ordinary choice.
"""
from collections import Counter
from .formation import checksum,exact
from .transduction import uses

LOTS=("R","C","N")

def witnesses(actions,observations):
    # The address is a script of [physical action, observed ID, source row].
    # Pushes have no evidence row because they are already stocked handles.
    known={}
    for i,head in enumerate(actions,1):
        known.setdefault(head,[[i,head,None]])
    effort=Counter()
    # Unit-cost prefix-closed binary application language. A derivation at
    # this width has children of strictly shorter width. Keep earliest edge
    # of the first possible width, and earliest directly available alias.
    for width in (3,5,7):
        for row,((f,x),v)in enumerate(observations.items()):
            effort["address_row_visits"]+=1
            if v is None or v in known or f not in known or x not in known:continue
            if len(known[f])+len(known[x])+1!=width:continue
            known[v]=known[f]+known[x]+[[0,v,row]]
            effort["address_found_"+str(width)]+=1
    return known,effort

def offers(actions,observations,models,cut):
    table,cost=witnesses(actions,observations)
    changed=[];old={3:[],5:[],7:[]};availability=[]
    for head,case in sorted(models.items()):
        m=case.get("learner")
        if not m or not uses(m["code"],"a")or not uses(m["code"],"s"):continue
        status=case["status"];recent=status in ("PROPOSE","REVISE")
        exact(recent or status=="MAINTAIN","bad fitted status")
        route=table.get(head);width=len(route)if route else None
        if recent:availability.append([head,status,width])
        if width in old:
            item=dict(head=head,status=status,support=len(m["support"]),training=case["training"],
                      rows=m["pair"],route=route)
            if recent:changed.append(item)
            else:old[width].append(item)
    # Before any outcome, match without replacement within the same physical
    # length. No unmeasured execution, prediction, or hidden callable syntax.
    pairs=[]
    for item in changed:
        others=old[len(item["route"])]
        if not others:continue
        cost["peer_comparisons"]+=len(others)
        other=min(others,key=lambda q:(abs(item["support"]-q["support"]),
                                       abs(item["training"]-q["training"]),q["head"]))
        others.remove(other);pairs.append(dict(R=item,C=other))
    body=dict(cut=cut,through=len(observations),candidates=availability,options=pairs)
    return dict(pre=body,seal=checksum(body)),cost

class Retrieval:
    """One-use cue per matched skill event, not an assigned episode."""
    def __init__(self,block):
        self.block=block;self.options=block["pre"]["options"]
        self.remaining=list(range(len(self.options)))
        self.pending=None;self.expected=[]
    def compete(self,c,book,legal,ordinary,u):
        exact(self.pending is None and not self.expected,"unreleased route")
        n=len(self.remaining)
        if not n:return None
        q=book.active;q["cost"]["address_competitions"]+=1
        # One average push mass per remaining option. The already sampled
        # ordinary action is independent of the decision to use an option.
        token=c.rng.random()
        index=int(token*(len(legal)+n))
        if index>=n:return None
        number=self.remaining.pop(index)
        lot=LOTS[c.rng.randrange(len(LOTS))]
        option=self.options[number]
        pre=dict(cut=book.review,episode=book.episode,book=self.block["seal"],option=number,
                 offered=n,token=token.hex(),ordinary=ordinary,draw=u.hex(),route=lot,
                 before=len(c.app_cache),bank=len(c.id_key),
                 paid=[c.exec_allocs,c.theory_allocs,c.cache_hits,c.total_steps])
        entry=dict(pre=pre,seal=checksum(pre))
        q["addresses"].append(entry);q["cost"]["address_selected_"+lot]+=1
        if lot=="N":return None
        self.pending=(entry,option[lot]["route"])
        return self.step(c,book,0,legal,[])
    def step(self,c,book,t,legal,stack):
        if self.pending is None:return None
        ticket,route=self.pending
        exact(ticket["pre"]["episode"]==book.episode and stack==self.expected and
              ticket["pre"]["before"]==len(c.app_cache) and ticket["pre"]["bank"]==len(c.id_key),
              "witnessed access drift")
        if t==len(route):
            exact(stack==[route[-1][1]],"wrong retrieved function")
            ticket["arrived"]=dict(step=t,head=stack[0],before=len(c.app_cache),bank=len(c.id_key))
            ticket["arrival_paid"]=[c.exec_allocs,c.theory_allocs,c.cache_hits,c.total_steps]
            self.expected=[];self.pending=None
            return None
        action,value,row=route[t]
        exact(action in legal,"address exceeds real horizon")
        if action:
            exact(c.actions[action-1]==value and row is None,"changed address leaf")
        else:
            b=self.expected.pop();a=self.expected.pop()
            exact(c.app_cache[a,b]==value and book.rows[a,b]==row,"changed address evidence")
        self.expected.append(value);book.active["cost"]["address_steps"]+=1
        return action
