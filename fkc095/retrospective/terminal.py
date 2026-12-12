"""Exploratory terminal inventory: a deficit of open investigations or a blocked agenda?
No learner runs here. No predicted answer is executed or supplied to a later agent.
"""
import gzip,json,sys
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from resource import getrusage,RUSAGE_SELF
from types import SimpleNamespace as NS
from time import process_time,perf_counter
from zipfile import ZipFile
from fkc045 import verify as V
from fkc047.observe import digest
from fkc046.run import blob
from fkc053.verify import need,raw
from protomind_core.core import PersistentEndoState
from fkc095.archive import put_atomic
from fkc095.choice_audit import PriorEvidence,Evidence,priorities,flatten,work


def inspect(cp):
    seed=cp["config"]["seed"]
    snap=cp["online_law_snapshot"]
    ext=PersistentEndoState.from_dict(cp["online_endo_state"])
    names=cp["online_theory"]["teids"]
    cache={(a,b):y for a,b,y in cp["app_cache"]}
    view=NS(cfg=NS(**cp["config"]),actions=cp["actions"],app_cache=cache,id_pair=cp["id_pair"],
            _online_endo_state=ext,online_theory=NS(teids=names),online_law_snapshot=snap)
    excluded=set(cp["inquiry"]["excluded"])
    past={r["child"] for page in cp["joint_review"]["pages"] for r in page["receipts"]}
    screen=PriorEvidence(view);proof=Evidence(screen)
    seq=[]
    for pair in ext.cand_eq:
        tag="==".join(pair)
        if tag in past or tag in excluded or "==".join(pair[::-1])in past:continue
        if pair in ext.verified_cache or pair in ext.proved or pair in ext.refuted_meta:continue
        src=ext.cand_src[pair]
        n=ext.lgg_pair_sup[pair] if src=="plotkin_lgg" else ext.cand_sup[pair]
        thr=ext._thr_for_src(src)
        if 0<n<thr:seq.append((thr-n,-n,sha256(f"{seed}/{tag}".encode()).hexdigest(),pair))
    seq.sort()
    need(seq[:384]==priorities(view,past,excluded),"priority mismatch")
    # Query only availability in earlier stored data; no new operation.
    def read(term,v):
        if type(term)is int:return names[term]
        if V.is_var(term):return v
        a=read(term[0],v)
        if a is None:return None
        b=read(term[1],v)
        return None if b is None else cache.get((a,b))
    def objected(a,b):
        for u in range(len(cp["id_pair"])):
            p=read(a,u)
            if p is None:continue
            q=read(b,u)
            if q is not None and p!=q and screen.values(p)!=screen.values(q):
                return (u,p,q)
        return None
    def item(tag,k):
        l,r,n=ext.cand_eq[k]
        if n!=1:return "other_arity",None
        a,b=V.T(l),V.T(r)
        if min(V.size(a),V.size(b))>9:return "size",None
        openings=[]
        for u in range(len(names)):
            q=[V.subst(x,{0:u})for x in (a,b)]
            options=[work(flatten(t),view) for t in q]
            if sorted(x[0]for x in options)!=["cached","new"]:continue
            side=int(options[0][0]=="cached")
            if V.size(q[side])>9:continue
            openings.append({"pair":options[side][1],"proposal":tag,"side":side,"assignment":[u],
                             "prediction":options[1-side][1],"ground":list(map(V.J,q))})
        if not openings:return "no_legal_missing_pair",None
        base=screen.classify(openings[0])[0]
        if base in ("OPEN","COUNTER"):return base,None
        proper=[q for q in openings if screen.known(V.T(q["ground"][q["side"]]),None)[0]is None]
        if not proper:return "answered",None
        if proof.general(tag):return "open_recoding",None
        new=next((q for q in proper if proof.single(q)is None),None)
        if new is None:return "single_recoding",None
        c=objected(a,b)
        if c:return "compound_contrary",list(c)
        # Deliberately omit the substance of the admissible question from the summary.
        return "bounded_opportunity",digest(new)
    index=list(range(len(seq)))
    out={}
    for label,indices in (("front",index[:384]),("next",index[384:768]),
                          ("outer",sorted(index[768:],key=lambda j:sha256(("unseen/"+str(seed)+"/"+"==".join(seq[j][3])).encode()).digest())[:384])):
        stats=Counter();shapes=Counter();traces=[]
        for j in indices:
            d,n,h,k=seq[j];rule="==".join(k)
            verdict,w=item(rule,k);stats[verdict]+=1
            shapes[ext.cand_src[k]+"/"+str(ext.cand_eq[k][2])]+=1
            traces.append([j,h,verdict,w])
        out[label]={"counts":dict(stats),"patterns":dict(shapes),"records":traces}
    return {"seed":seed,"eligible":len(seq),"unverified":len(ext.cand_eq),"sections":out}


def run(home,c):
    r=Path(home);begin=process_time();clock=perf_counter()
    receipts=sorted((r/(c+"-pack")).glob("*.json"));out=[]
    for item in receipts:
        x=json.loads(item.read_bytes());s=x["seeds"][0]
        path=item.parent/x["name"];k=f"{s}/U.json.gz"
        need(sha256(path.read_bytes()).hexdigest()==x["sha256"],"original bytes")
        with ZipFile(path)as z:rawdata=z.read(k)
        need(x["members"][k]==sha256(rawdata).hexdigest(),"wrong arm")
        doc=json.loads(gzip.decompress(rawdata))
        need(doc["arm"]=="U"and doc["seed"]==s,"wrong terminal")
        results=inspect(doc["state"]);results["member"]=x["members"][k]
        out.append(results)
        print(c,s,results["eligible"],[b["counts"] for b in results["sections"].values()],flush=True)
    need(len(out)==(2 if c=="pilot"else 6),"missing history")
    report={"status":"EXPLORATORY ONLY. No test conducted. No score or model input.",
            "checked":"All individual promoted-name assignments under each sampled proposition; unwitnessed by prior physical disagreement or instantiated access path under bounded policy. This does not rule out every other proof or establish new knowledge.",
            "cohort":c,"histories":out,"cpu_s":process_time()-begin,"wall_s":perf_counter()-clock,
            "peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}
    put_atomic(r/(c+"_terminal.json"),blob(report)+b"\n")
    print("DONE",report["cpu_s"],flush=True)
if __name__=="__main__":run(sys.argv[1],sys.argv[2])
