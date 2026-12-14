"""Competition between procedures a learner has already induced.
No task schedule or physical answer is available here. The forecast keys are
constructor digests; only the actor can enter subsequent responses as evidence.
"""
from hashlib import sha256
from .formation import exact,checksum
from .transduction import token,locate,apply

LOTS=("Q","P","B")
BRANCHES={"FIRST":"contest_rival","SECOND":"contest_incumbent",
          "OTHER":"contest_both","UNANSWERED":"unresolved"}

def compare(table,f,x,bounded,digest,cost):
    case=table.get(f)
    if not case or not case.get("rival"):return "single",None
    programs=(case["learner"],case["rival"])
    if any(g and token(locate(x,g[0]))!=g[1]for g in (z["guard"]for z in programs)):
        return "disjoint",None
    out=[]
    for prog in programs:
        cost["rival_calls"]+=1;cost["rival_weight"]+=prog["n"]
        u=apply(prog["code"],x)
        out.append(u)
    if any(y is None for y in out):return "missing",None
    if not all(bounded(y)for y in out):return "bound",None
    if out[0]==out[1]:return "agree",None
    keys=[digest(y)for y in out]
    exact(keys[0]!=keys[1],"forecast digest collision")
    return "dispute",keys

def ask(book,c,stack,legal,t,addresses,bounded,digest):
    cost=book.active["cost"];cost["question_menus"]+=1
    options=[];push=[];present=set()
    for a in legal:
        f,x,_=addresses(stack,c.actions,a)
        if f<2 or f==x or (f,x)in c.app_cache:continue
        cost["question_unmeasured"]+=1
        if a:push.append(a)
        key=(f,x)
        if key not in book.question_cache:
            cost["question_distinct"]+=1
            book.question_cache[key]=compare(book.current,f,book.form(c,x),bounded,digest,cost)
        state,pair=book.question_cache[key]
        cost["screen_"+state]+=1;present.add(state)
        if pair:options.append([a,f,x,*pair])
    for state in present:cost["menu_"+state]+=1
    if not options:return None
    # All substantive conditionals precede the draw. Positions do not contain
    # any unobserved outcome, action value lookup or extra policy RNG call.
    pre=dict(period=book.active["period"],cut=book.review,episode=book.episode,step=t,
             rows=len(c.app_cache),bank=len(c.id_key),push=push,options=options,
             branches=BRANCHES)
    cost["questions"]+=1
    return dict(pre=pre,seal=checksum(pre))

def number(salt,seed,v):
    name=f"{salt}:{seed}:{v['period']}:{v['episode']}:{v['step']}"
    return int.from_bytes(sha256(name.encode("ascii")).digest()[:8],"big")

def favor(legal,w,base,d,keys,u):
    total=sum(d.values());point=u*(base*(2+bool(total)))
    running=0.
    for a,t in zip(legal,w,strict=True):
        if total:t+=base*(d.get(a,0)/total)
        if a in keys:t+=base*(1/len(keys))
        running+=t
        if running>=point:return a
    return legal[-1]

def choose(question,seed,legal,w,base,d,u,ordinary,shift):
    pre=question["pre"];push=pre["push"]
    k=number("issue_rotation",seed,pre)%max(1,len(push))
    scored={a:1 for a,*_ in pre["options"]}
    rotate=shift(push,scored,k)
    exact(len(rotate)==len(scored)and (0 in scored)==(0 in rotate),"incorrect control")
    views=[favor(legal,w,base,d,points,u)for points in (scored,rotate)]+[ordinary]
    slot=number("issue_assignment",seed,pre)%3
    action=views[slot]
    selected=next((i for i,row in enumerate(pre["options"])if row[0]==action),None)
    question.update(lot=LOTS[slot],rotation=k,views=views,selected=selected)
    return action
