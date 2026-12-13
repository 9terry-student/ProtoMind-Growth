"""Prospective applications of calculations acquired from direct examples.
No evaluator, physical query, or initial assignment enters the ledger.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from .formation import checksum,canonical,exact
from .transduction import locate,token,uses,apply,tuples
from .intent import paid,code,MAX_PAIRS
from .retrieval import witnesses

LOTS=("T","P","B")

def identity(item):
    if not item:return None
    return checksum([item["code"],item["guard"]])

def saved(item):
    if not item:return None
    g=item["guard"]
    return dict(code=tuples(item["code"]),n=item["n"],guard=tuples(g) if g else None)

class Acquisitions:
    """The first review of the unbroken current version, from ordinary records.
    Drop an earlier version from routing, never from historical storage.
    """
    def __init__(self):
        self.live={};self.actual={};self.previous=None

    def observe(self,page):
        for z in page["decisions"]:
            if z["status"]=="ANSWER" and z["kind"]=="DIRECT":
                pr=z["pre"];k=z["row"]
                exact(k not in self.actual and k>=page["rows_before"],"unpaid example")
                self.actual[k]=("Q"if pr.get("intent")and pr["intent"][1]=="Q"else
                                "T"if pr.get("prospect")and pr["prospect"][1]=="T"else "direct")
        if "review"not in page:return
        review=page["review"];old=self.previous
        exact(old and old["period"]==review["period"]-4,"broken formation window")
        for h,case in review["procedures"].items():
            f=int(h);a=case["learner"];state=case["status"]
            if state=="MAINTAIN":continue
            self.live.pop(f,None)
            if not a or f<2:continue
            exact(state in ("PROPOSE","REVISE"),"unrecorded program change")
            old_version=old["procedures"].get(str(f),{}).get("learner")
            exact((old_version is None)==(state=="PROPOSE"),"version missing")
            direct=[k for k in a["support"] if k in self.actual]
            if not direct:continue
            challenged=set(case["incumbent_objections"])
            receipt=dict(f=f,birth=review["period"],kind=state,
                         acquired=identity(a),previous=identity(old_version),
                         roles=[[r,self.actual[r],r in challenged,r in a["pair"]] for r in direct])
            self.live[f]=(receipt,saved(old_version))
        self.actual={};self.previous=review

    @classmethod
    def from_native(cls,prior):
        obj=cls()
        obj.previous=prior["prior"]["pages"][-1]["review"]
        for page in prior["pages"]:obj.observe(page)
        return obj

def built(a):
    return a is not None and uses(a["code"],"s") and (uses(a["code"],"a")or uses(a["code"],"l"))

def observed_forecast(case,x,bounded,digest,known,cost):
    """One passive projection for every selected uncached root, never a score."""
    item=case.get("learner")
    if not built(item):return None
    tag,y=project(item,x,bounded,cost,"assembly")
    return [tag,digest(y),bool(y is not None and y not in known),uses(item["code"],"a")]

def project(program,x,bounded,cost,prefix="forward"):
    if not program:return "absent",None
    test=program.get("guard")
    if test and token(locate(x,test[0]))!=test[1]:return "outside",None
    cost[prefix+"_calls"]+=1;cost[prefix+"_weight"]+=program["n"]
    y=apply(program["code"],x)
    if y is None:return "missing",None
    if not bounded(y):return "bound",None
    return "available",y

def inventory(seed,cut,actions,observed,bank,models,read,known,acquired,bounded,digest):
    exact(0<len(known)<=bank and acquired.previous["period"]==cut and not acquired.actual,
          "unready prospective book")
    paths,effort=witnesses(actions,observed)
    cost=Counter({"forward_"+k:v for k,v in effort.items()})
    families=[];options=[];proof=sha256()
    selected=[]
    for f,(note,_) in sorted(acquired.live.items()):
        a=models[f]["learner"]
        exact(a and identity(a)==note["acquired"] and
              all(i in a["support"]for i,*_ in note["roles"]),"lost formation identity")
        if built(a):selected.append(f)
    cost["forward_acquired"]=len(acquired.live)
    cost["forward_heads"]=len(selected)
    cost["forward_bank"]=len(paths)
    for f in selected:
        h=paths.get(f);width=len(h) if h else 0
        note,old=acquired.live[f]
        case=models[f];program=case["learner"]
        groups=defaultdict(list);counts=Counter();unpaired=[]
        if not width:counts["unwitnessed"]=bank
        else:
            for i in range(bank):
                if cost["forward_examined"]>=MAX_PAIRS:break
                cost["forward_examined"]+=1
                if i==f:counts["self"]+=1;continue
                if (f,i) in observed:counts["observed"]+=1;continue
                g=paths.get(i)
                if not g or len(g)+width+1>9:counts["remote"]+=1;continue
                x=read(i)
                state,y=project(program,x,bounded,cost)
                if y is None:
                    counts[state]+=1
                    continue
                novel=y not in known
                counts["unseen"if novel else"known"]+=1
                forecast=digest(y)
                proof.update(canonical([f,i,novel,forecast]));proof.update(b"\n")
                groups[len(g)].append([i,novel,forecast])
        for n,group in sorted(groups.items()):
            targets=[m for m,q in enumerate(group) if q[1]]
            if not targets:continue
            if len(group)<2:
                unpaired.append(group[0])
                continue
            k=code("new_target",seed,cut,f,n)%len(targets)
            i=targets[k];j=code("new_peer",seed,cut,f,n)%(len(group)-1)
            j+=int(j>=i)
            def point(index):
                a,novel,forecast=group[index];x=read(a)
                compare={}
                for kind,model in (("before",old),("early",case["early"]),("single",case["single"]),
                                   ("rival",case["rival"])):
                    tag,y=project(model,x,bounded,cost)
                    compare[kind]=[tag,digest(y)]
                return dict(rank=index,x=a,route=paths[a],candidate=novel,forecast=forecast,
                            compare=compare)
            options.append(dict(f=f,route=h,width=n,pool=len(group),
                                targets=len(targets),rank=k,T=point(i),P=point(j)))
        cost.update({"forward_"+key:v for key,v in counts.items()})
        families.append(dict(f=f,width=width,counts=dict(counts),origin=note,unpaired=unpaired,
                             binary=uses(program["code"],"a")))
        if cost["forward_examined"]>=MAX_PAIRS:break
    cost["forward_unvisited"]=len(selected)*bank-cost["forward_examined"]-cost["forward_unwitnessed"]
    cost["forward_options"]=len(options)
    pre=dict(cut=cut,through=len(observed),bank=bank,limit=MAX_PAIRS,counts=dict(cost),
             families=families,options=options,stream=proof.hexdigest())
    return dict(pre=pre,seal=checksum(pre)),cost

class Prospects:
    """One use per (head, argument-width) per review interval.
    The optional instruction bundle only prepares two operands on the stack.
    The root still belongs to the normal policy. No replacement on expiry.
    """
    def __init__(self,block):
        self.block=block
        self.options=block["pre"]["options"]
        self.left=list(range(len(self.options)))
        self.pending=None;self.expected=[]
    def compete(self,c,book,legal,ordinary):
        exact(not self.pending and not self.expected,"unfinished planned route")
        if not self.left:return None
        page=book.active;episode=book.episode
        for i in self.left[:]:
            entry=self.options[i];f=entry["f"]
            stale=[tag for tag in ("T","P") if (f,entry[tag]["x"]) in c.app_cache]
            if stale:
                self.left.remove(i)
                page["forward_expired"].append([episode,i,len(c.app_cache),stale])
        n=len(self.left)
        if not n:return None
        page["cost"]["forward_competitions"]+=1
        coords=(c.cfg.seed,page["period"],episode)
        pick=code("new_admit",*coords)%(len(legal)+n)
        if pick>=n:return None
        i=self.left.pop(pick);entry=self.options[i]
        lot=LOTS[code("new_assignment",*coords)%3]
        pre=dict(episode=episode,cut=book.review,book=self.block["seal"],number=i,
                 offered=n,rank=pick,lot=lot,ordinary=ordinary,paid=paid(c),
                 before=len(c.app_cache),bank=len(c.id_key))
        ticket=dict(pre=pre,seal=checksum(pre))
        page["prospects"].append(ticket);page["cost"]["forward_selected_"+lot]+=1
        if lot=="B":return None
        self.pending=(ticket,entry["route"]+entry[lot]["route"])
        return self.step(c,book,0,legal,[])
    def step(self,c,book,t,legal,stack):
        ticket,route=self.pending
        pr=ticket["pre"]
        exact(pr["episode"]==book.episode and stack==self.expected and
              pr["before"]==len(c.app_cache) and pr["bank"]==len(c.id_key),
              "changed evidence during planned prefix")
        if t==len(route):
            item=self.options[pr["number"]]
            exact(0 in legal and stack==[item["f"],item[pr["lot"]]["x"]]
                  and tuple(stack)not in c.app_cache,"wrong planned address")
            ticket["arrival"]=dict(step=t,paid=paid(c),legal=len(legal),root=list(stack))
            self.expected=[];self.pending=None
            return None
        a,y,r=route[t]
        exact(a in legal,"unreachable witnessed instruction")
        if a:exact(c.actions[a-1]==y and r is None,"wrong stock handle")
        else:
            x=self.expected.pop();f=self.expected.pop()
            exact(c.app_cache[f,x]==y and book.rows[f,x]==r and r<self.block["pre"]["through"],
                  "changed witness row")
        self.expected.append(y);book.active["cost"]["forward_steps"]+=1
        return a
