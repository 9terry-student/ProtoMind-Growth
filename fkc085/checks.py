"""Independent graph, normal syntax and right-to-left transducer checks."""
from collections import defaultdict
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053.verify import need
from fkc077.space import X,only_named
from fkc077.retrospective.splits import enter


def independently_link(edges):
    # Enumerate the potential missing pairs, not the earlier central links.
    D=defaultdict(set);E=defaultdict(set)
    for i,j in edges:D[i].add(j);E[j].add(i)
    out={}
    for b in D:
        for v in E:
            if v in D[b]:continue
            via=sorted((i,j) for i in E[v] for j in D[b]&D[i])
            if via:out[b,v]=via
    return out


def syntax(tree):
    todo=[(tree,False)];n=k=0;active=False
    while todo:
        v,left=todo.pop();n+=1
        if v[0]=="F":
            need(v[1]==0,"unexpected free label")
            k+=1;active|=left
        elif v[0]=="A":todo.extend(((v[1],True),(v[2],False)))
        elif v[0]=="L":todo.append((v[1],False))
        else:need(v[0]=="B","bad node")
    if not k:tag="CONSTANT"
    elif n==1:tag="IDENTITY"
    elif not active:tag="CLOSED_GROWTH"
    elif tree[0]=="A":tag="OPEN_GROWTH"
    else:tag="UNRESOLVED"
    return tag,k,n


def readout(word):
    def act(enc,dec):
        n=0
        for letter in reversed(word):
            if letter=="Q":
                if enc=="V":n+=1
                enc="U"
            elif letter=="P":enc="V"
            else:raise ValueError("bad program")
        return n+int(enc=="V" and dec=="B")
    return [act("U","A"),act("U","B"),act("V","A")]


def validate_word(cert,form,probe,max_length):
    if cert["status"]=="UNKNOWN":return False
    category,k,n=syntax(form)
    need(category=="CLOSED_GROWTH" and cert["status"]=="VERIFIED" and cert["closed_input"]==probe
         and cert["multiplicity"]==k and cert["other_nodes"]==n-k and digest(form)==digest(cert["gap_form"])
         and [u[0] for u in cert["identity_support"]]==["AU","AV","BU","PP","QQ"],"bad operator check")
    rows=cert["finite_tests"];sizes=cert["power_sizes"];ids=cert["power_hashes"]
    words=[""]+[(p*max_length)[:j] for j in range(1,max_length+1) for p in ("PQ","QP")]
    need(len(ids)==len(set(ids))==len(sizes) and all(v==k*u+n-k>u for u,v in zip(sizes,sizes[1:]))
         and [z[0] for z in rows]==words and len({tuple(z[1]) for z in rows})==len(words),"power or word coverage")
    need(len(ids)==1+max(max(readout(w)) for w in words) and sizes[0]>0 and
         len({z[1] for z in cert["identity_support"][:3]})==1 and
         cert["identity_support"][0][1]==digest(("F",0)) and
         all(z[1]!=cert["identity_support"][0][1] for z in cert["identity_support"][3:]),"degenerate checks")
    for word,code,values in rows:
        need(code==readout(word) and values==[ids[t] for t in code],"wrong word observations")
    return True


def validate(g,active,initial,prior,memory,probe,p,earlier):
    terms=list(map(V.T,g["terms"]));edges={};forms=g["forms"];stats=g["counts"]
    need(terms==sorted(set(terms),key=lambda t:(V.size(t),V.skey(t))),"wrong factors")
    for i,j,k,age,u,novel,dist in g["edges"]:
        a,b=V.parse_key(k)
        if a==X:a,b=b,a
        need(0<=i<len(terms) and 0<=j<len(terms) and (i,j) not in edges and k in active and
             a==enter(terms[i],terms[j]) and b==X and isinstance(dist,list) and len(dist)==3 and dist[1]!=dist[2],"unsupported edge")
        need(age==("carried" if k in initial else "returned" if k in prior else "first") and
             novel==("represented" if u in memory["forms"] else "unknown" if memory["unresolved"] else "distinct"),"role mismatch")
        edges[i,j]=[k,age,novel]
    pairs=independently_link(edges)
    need(len(edges)==stats["edges"] and len(g["gaps"])==stats["missing_corners"]==len(pairs) and
         sum(len(s) for s in pairs.values())==stats["open_corner_paths"],"network coverage")
    for key,(value,kind,k,n) in forms.items():
        need(key==digest(value) and syntax(value)==(kind,k,n),"wrong normal form classification")
    pool=[];direct=0;induced=0;semantic=0
    for q,L in zip(g["gaps"],sorted(pairs),strict=True):
        b,v,count,kind,code,rep,gains,certified,first=q
        need((b,v)==L and count==len(pairs[L]) and tuple(rep)==pairs[L][0] and
             kind==(forms[code][1] if code is not None else "UNKNOWN"),"gap evidence")
        fresh=[];distinct=[]
        for i,j in pairs[L]:
            a,e,d=edges[i,j],edges[i,v],edges[b,j]
            if a[1]=="carried" and {e[1],d[1]}=={"carried","first"}:
                fresh.append((i,j));item=next(h for h in (e,d) if h[1]=="first")
                if item[2]=="distinct":distinct.append((i,j))
        need(len(fresh)==gains and len(distinct)==certified and first==(list(distinct[0]) if distinct else None),"new edge cases")
        if kind!="CLOSED_GROWTH":continue
        direct+=count;induced+=gains;semantic+=certified
        for i,j in (pairs[L] if earlier else distinct):
            price=sum(V.size(terms[t]) for t in (i,i,j,j,b,v));pool.append((price,i,j,b,v))
    need(direct==stats["closed_triples"] and induced==stats.get("emerging_closed_triples",0)
         and semantic==stats.get("distinct_emerging_closed_triples",0),"triple counts")
    chosen=sorted(pool)[:p["witness_cap"]];tests=g["tests"];success=[]
    need([(q["cost"],*q["indices"]) for q in tests]==chosen,"selected a different illustration")
    entries={(q[0],q[1]):q[4] for q in g["gaps"]}
    for ix,q in enumerate(tests):
        i,j,b,v=q["indices"];key=entries[b,v]
        need(q["keys"]==[edges[h][0] for h in ((i,j),(i,v),(b,j))],"different laws tested")
        test=q["checks"]
        if validate_word(test,forms[key][0],probe,p["short_word_length"]):
            need(test["P"]==V.J(enter(terms[v],terms[i])) and test["Q"]==V.J(enter(terms[j],terms[b])) and
                 test["H"]==V.J(enter(terms[b],terms[v])),"swapped operators")
            success.append(ix)
    return {"eligible":len(pool),"selected":len(tests),"verified":success,"unknown":len(tests)-len(success),"vote":bool(success)}


def score(r,trial):
    first=r["network"];second=trial["network"];a=r["assessment"];b=trial["assessment"]
    need(a["vote"]==bool(a["verified"]) and b["vote"]==bool(b["verified"]),"incorrect witness")
    t=trial["terminal"];new=set(t["active_red"]+t["balanced"]);old=set(r["active_red"]+r["balanced"])
    births=trial["fresh_edges"]
    need(births.keys()=={e[2] for e in second["edges"] if e[3]=="first"} and
         all(x["key"]==k and k in new-old for k,x in births.items()),"wrong age or source")
    counted={}
    for label,w,data in [("earlier",first,a),("terminal",second,b)]:
        for k,v in w["counts"].items():counted[label+"_"+k]=v
        for k in ("eligible","selected","unknown"):counted[label+"_"+k]=data[k]
        counted[label+"_verified"]=len(data["verified"])
    counted.update(earlier_reverse_classes=len(r["memory"]["forms"]),prior_unknowns=len(r["memory"]["unresolved"]),
                   first_edge_keys=len(births))
    for j in b["verified"]:
        q=second["tests"][j]["keys"]
        need(q[0] in old&new and len(set(q)&births.keys())==1 and len(set(q)&old&new)==2 and
             not r["memory"]["unresolved"],"not a newly assembled witness")
    return {"counts":counted,"H1":a["vote"],"H2":b["vote"]}
