"""Plan witnessed routes to distinguish empirical calculations, without calling a root.
Only learner-side chronological state and syntactic computations are available.
"""
from collections import Counter,defaultdict
from hashlib import sha256
from .issues import compare, BRANCHES, LOTS
from .retrieval import witnesses
from .formation import checksum,canonical,exact

MAX_PAIRS=1<<23

def code(tag,*numbers):
    data=":".join([tag,*map(str,numbers)])
    return int.from_bytes(sha256(data.encode("ascii")).digest()[:8],"big")

def inventory(seed,cut,actions,observed,bank,models,read,bounded,digest):
    paths,effort=witnesses(actions,observed)
    cost=Counter({"plan_"+k:v for k,v in effort.items()})
    effects=Counter();families=[];options=[];proof=sha256()
    count=len(observed)
    rivals=sorted(f for f,case in models.items() if f>=2 and case.get("rival"))
    cost["plan_heads"]=len(rivals);cost["plan_eligible_bank"]=len(paths)
    # One read of each eligible (f,x) in a deterministic, bounded survey.
    # Classifications outside the nine-step horizon can NEVER earn action mass.
    for f in rivals:
        exact(f<bank and models[f]["learner"],"missing retained calculation")
        h=paths.get(f);width=len(h) if h else 0
        if width:cost["plan_heads_with_path"]+=1
        pools=defaultdict(list);impasses=[];missing=[];counts=Counter()
        for x in range(bank):
            if cost["plan_visited"]>=MAX_PAIRS:break
            cost["plan_visited"]+=1
            if f==x:
                counts["self"]+=1
                continue
            if (f,x)in observed:
                counts["observed"]+=1
                continue
            route=paths.get(x)
            within=bool(width and route and width+len(route)+1<=9)
            outcome,pred=compare(models,f,read(x),bounded,digest,effects)
            key=("near_"if within else"far_")+outcome
            counts[key]+=1
            if pred:
                proof.update(canonical([f,x,within,pred]));proof.update(b"\n")
                if not within and len(missing)<2:missing.append([x,pred])
            if within:pools[len(route)].append([x,outcome,pred])
        for span,group in sorted(pools.items()):
            offered=[i for i,q in enumerate(group)if q[2]]
            if not offered:continue
            if len(group)==1:
                impasses.append(group[0])
                counts["isolated"]+=1
                continue
            k=code("focal",seed,cut,f,span)%len(offered)
            i=offered[k]
            # The comparison gets a different address with precisely the same
            # head and witness lengths. No filter on the comparison forecast.
            j=code("peer",seed,cut,f,span)%(len(group)-1)
            j+=int(j>=i)
            def point(index):
                x,kind,pred=group[index]
                return dict(rank=index,x=x,route=paths[x],state=kind,forecast=pred)
            options.append(dict(f=f,route=h,width=span,pool=len(group),
                                conflicts=len(offered),rank=k,Q=point(i),P=point(j)))
        cost.update({"plan_"+key:v for key,v in counts.items()})
        families.append(dict(f=f,width=width,counts=dict(counts),isolated=impasses,remote=missing))
        if cost["plan_visited"]>=MAX_PAIRS:break
    cost["plan_unvisited"]=bank*len(rivals)-cost["plan_visited"]
    cost["plan_options"]=len(options)
    cost["plan_calls"]=effects["rival_calls"];cost["plan_weight"]=effects["rival_weight"]
    before=dict(cut=cut,through=count,bank=bank,branches=BRANCHES,limit=MAX_PAIRS,
                counts=dict(cost),families=families,options=options,stream=proof.hexdigest())
    return dict(pre=before,seal=checksum(before)),cost

def paid(c):
    return [c.exec_allocs,c.theory_allocs,c.cache_hits,c.total_steps]

class Intent:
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
            stale=[tag for tag in ("Q","P") if (f,entry[tag]["x"]) in c.app_cache]
            if stale:
                self.left.remove(i)
                page["expired"].append([episode,i,len(c.app_cache),stale])
        n=len(self.left)
        if not n:return None
        page["cost"]["plan_competitions"]+=1
        coords=(c.cfg.seed,page["period"],episode)
        pick=code("admit",*coords)%(len(legal)+n)
        if pick>=n:return None
        i=self.left.pop(pick);entry=self.options[i]
        lot=LOTS[code("intent",*coords)%3]
        pre=dict(episode=episode,cut=book.review,book=self.block["seal"],number=i,
                 offered=n,rank=pick,lot=lot,ordinary=ordinary,paid=paid(c),
                 before=len(c.app_cache),bank=len(c.id_key))
        ticket=dict(pre=pre,seal=checksum(pre))
        page["intents"].append(ticket);page["cost"]["plan_selected_"+lot]+=1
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
        self.expected.append(y);book.active["cost"]["plan_steps"]+=1
        return a
