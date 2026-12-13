"""Pre-mature negative cases and comparison of the replay loop with the frozen stock loop."""
import ast,inspect,json,sys,textwrap
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from time import process_time,perf_counter
from resource import getrusage,RUSAGE_SELF
from fkc046.run import blob
from fkc053.verify import need
from protomind_core import ProtoMindCore
from . import shadow_period
from .source import ROOT,PARENT,plan_for,source
from .archive import put_atomic,read
from .operational.conditional import ConditionBook as Notebook
from . import scope_audit as E, shadow_expansion
from types import SimpleNamespace
from fkc047.observe import digest

def static():
    imports=set()
    for f in (ROOT/"operational").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node,ast.Import):imports.update(x.name.split(".")[0] for x in node.names)
            if isinstance(node,ast.ImportFrom):
                if node.level:
                    need(node.level==1 and node.module in (None,"core","formation","inquiry","gap","answer","agenda","contrast","paired","history","scope","nested","planning","conditional","reconsider","sk_engine","verifier"),
                         "unexpected internal import")
                else:imports.add(node.module.split(".")[0])
    need(imports<=sys.stdlib_module_names,"external runtime import")
    for name in ("planning.py","nested.py","scope.py","sk_engine.py","verifier.py","formation.py","reconsider.py" ,"inquiry.py","gap.py","answer.py","agenda.py","contrast.py","paired.py","history.py"):
        need((PARENT/"operational"/name).read_bytes()==(ROOT/"operational"/name).read_bytes(),
             "operational mathematics or referral policy changed")
    def neutral(path):
        code=(path/"operational"/"core.py").read_text()
        t=ast.parse(code)
        for node in t.body:
            if isinstance(node,ast.ClassDef) and node.name=="ProtoMindCore":
                node.body=[x for x in node.body if not
                    (isinstance(x,ast.FunctionDef) and x.name in ("from_checkpoint","adopt")) and not
                    (isinstance(x,ast.Assign) and any(isinstance(u,ast.Name) and u.id=="VERSION" for u in x.targets))]
        return ast.dump(t)
    need(neutral(ROOT)==neutral(PARENT),"unexpected operational difference")
    base=textwrap.dedent(inspect.getsource(ProtoMindCore.step_period))
    restored=inspect.getsource(shadow_period.replay_period).replace("def replay_period(","def step_period(")
    clean="\n".join(l for l in restored.splitlines()if "self._execution_replay." not in l)
    need(ast.dump(ast.parse(clean))==ast.dump(ast.parse(base)) and len(restored.splitlines())==len(base.splitlines())+3,
         "replay changed stock execution")
    x=textwrap.dedent(inspect.getsource(ProtoMindCore.expand_equational_knowledge))
    y=inspect.getsource(shadow_expansion.expand_equational_knowledge)
    hook="        if enable_refutation_spec and rd == 1:\n            self._execution_replay.restrict(\n                refuted_cands, tool_eids, max_pat_size, seen, _is_joinable,\n                _test_cand, gate_counts[\"refutation_spec\"], rd_counts[\"refutation_spec\"],\n            )\n\n"
    need(y.count(hook)==1 and ast.dump(ast.parse(x))==ast.dump(ast.parse(y.replace(hook,""))),
         "replay changed expansion")
    return {"independent_shadow_stock_outside_hook":True,"imports":sorted(imports),"unaltered_reference_after_three_instrument_lines":True,
            "source":sha256(base.encode()).hexdigest()}

def suppression_control(b):
    # Synthetic binding-only test of an assessor defect in the previous stage.
    # These values never go into a real learner, archived observation, or score.
    from .choice_audit import publish
    ledger={};proposal="synthetic-control";proof={"parents":["fixture"]}
    first={"index":6,"question":{"proposal":proposal},"result":{"kind":"EXPLAIN","proof":proof}}
    last={"index":7,"question":{"proposal":proposal},"result":{"kind":"REUSE","note":[b+1,6,digest(proof)]}}
    drafted={"resolved":[first]};repeat={"resolved":[last]};suppressed={"resolved":[]}
    temporary=ledger.copy();publish(temporary,b+1,drafted)
    publish(ledger,b+1,suppressed)
    need(temporary and not ledger,"instruction dropped by override still published")
    try:publish(ledger,b+2,repeat)
    except ValueError:pass
    else:raise ValueError("shadow receipt accepted")
    publish(ledger,b+1,drafted);publish(ledger,b+2,repeat)
    need(ledger==temporary and ledger[proposal]==(b+1,6,proof),"published receipt lost")
    for delta in [0,2]:
        altered=deepcopy(repeat);altered["resolved"][0]["result"]["note"][0]=b+delta
        try:publish(ledger,b+2,altered)
        except ValueError:pass
        else:raise ValueError("date change accepted")
    return dict(phantom_reuse_rejected=True,published_reuse_verified=True,stale_and_same_period_rejected=True)

def controls(home):
    start=process_time();wall=perf_counter();info=static();p=plan_for("pilot")
    s=p["seeds"][0];old,_,_=source(p,s)
    docs,_=read(p,home,s);cp=docs["E"]["state"];book=cp["inquiry"]
    b=p["boundary"];state=cp["joint_review"]["seal"];end=p["periods"]
    restored=Notebook.restore(book,state,end)
    need(restored.export(state)==book and restored.tried,"prior specialist history missing")
    x=book["pages"][0];q0=x["plans"][0]
    need(x["period"]==b+1 and "conditional"in q0,"no treatment control in pilot")
    bad=[]
    # Copy just the list and one modified page where safe; the remaining
    # authenticated objects are never mutated.
    for name in ("anchor","clock","remove","reverse","prehistory","seal","source","assignment",
                 "binding","receipt","offer","support","alternative","choice","date","positive","negative",
                 "segregation","counterexample","release","future","eligible","inventory","bypass",
                 "outside","signature","exclusion","state","hidden","prior_seal"):
        fake=dict(book,pages=list(book["pages"]),header=book["header"].copy())
        fake["pages"][0]=page=deepcopy(x)
        menu=page["search"]["conditional"];u=page["plans"][0]
        if name=="anchor":fake["header"]["anchor"]="0"*64
        elif name=="clock":page["period"]+=1
        elif name=="remove":fake["pages"].pop()
        elif name=="reverse":fake["pages"].reverse()
        elif name=="prehistory":
            fake["prior"]=deepcopy(book["prior"]);fake["prior"]["pages"][0]["period"]+=1
        elif name=="seal":fake["seal"]="f"*64
        elif name=="source":u["proposal"]+="?"
        elif name=="assignment":u["assignment"]=[]
        elif name=="binding":u["conditional"]["value"]=-1
        elif name=="receipt":page["commitment"]="x"
        elif name=="offer":menu["ordered"]="changed"
        elif name=="support":menu["review"]["cases"][0]["models"][0]["support"][0]+=1
        elif name=="alternative":u["conditional"]["B"][-1]^=1
        elif name=="choice":menu["choices"]["survey"].pop()
        elif name=="date":u["conditional"]["cut"]+=4
        elif name=="positive":u["conditional"]["E"][-1]^=1
        elif name=="negative":u["prediction"]=-1
        elif name=="segregation":fake["header"]["mode"]="W"
        elif name=="counterexample":page["trials"][0]["status"]="BRIDGE_AGREEMENT"
        elif name=="release":page["search"]["released"]=-1
        elif name=="future":page["rows_before"]+=1
        elif name=="eligible":menu["tally"]["reachable"]+=1
        elif name=="inventory":page["bank_before"]+=1
        elif name=="bypass":page["plans"].append({})
        elif name=="outside":u["conditional"]["recipe"]="external"
        elif name=="signature":page["previous"]="0"*64
        elif name=="exclusion":fake["excluded"]=[]
        elif name=="state":fake["state"]="0"*64
        elif name=="hidden":page["search"]["advice"]={}
        elif name=="prior_seal":fake["header"]["prior_seal"]="x"
        try:Notebook.restore(fake,state,end)
        except (ValueError,KeyError,IndexError):bad.append(name)
        else:raise ValueError("accepted "+name)

    from .replay import anchor
    from .choice_audit import Independent,PriorEvidence
    from .conditional_audit import regenerate
    c=ProtoMindCore.from_checkpoint(anchor(old,p)["final_checkpoint"])
    inspector=Independent("E",old,docs["E"],{})
    plans,test=regenerate(c,b+1,inspector,PriorEvidence(c))
    need(plans==x["plans"] and test==x["search"]["conditional"] and
         x["plans"]==docs["B"]["state"]["inquiry"]["pages"][0]["plans"],"pilot reconstruction")
    fake=deepcopy(book)
    forged=fake["pages"][0]["plans"][0]["conditional"]
    original=forged["E"][0];forged["E"][0]=x["rows_before"]
    tip=digest(fake["header"])
    for pg in fake["pages"]:
        pg["previous"]=tip
        pg["commitment"]=digest({k:v for k,v in pg.items()if k not in ("trials","commitment")})
        tip=digest(pg)
    fake["tip"]=tip;fake["seal"]=digest({k:v for k,v in fake.items()if k!="seal"})
    Notebook.restore(fake,state,end)
    need(plans!=fake["pages"][0]["plans"] and plans[0]["conditional"]["E"][0]==original<x["rows_before"],
         "unbacked future identity")
    pair=list(c.app_cache)[original]
    need(c.app_cache[pair]is not None,"unwitnessed feature")
    c.app_cache[pair]=None
    reduced,_=regenerate(c,b+1,inspector,PriorEvidence(c))
    need(not any(z["proposal"]==q0["proposal"]and z["conditional"]["value"]==q0["conditional"]["value"]
                 and z["conditional"]["E"][0]==original for z in reduced),"missing feature ignored")
    checks=0
    for mode in ("W","D","other"):
        try:Notebook(mode,b,"bad",old["inquiry"])
        except ValueError:checks+=1
        else:raise ValueError("unknown arm accepted")
    actor=Notebook("E",b,"bad",old["inquiry"]);actor.skeletons=[[1]]
    try:actor.begin(c,b+1)
    except ValueError:checks+=1
    else:raise ValueError("external actions accepted")
    need(len(bad)==30 and checks==4,"control coverage")
    note=suppression_control(b)
    out={"static":info,"tamper_cases":bad,"wrong_channels":checks,"changed_commitment_rejected":True,
         "notebook_control":note,"rehashed_field":"future_context_row","rehashed_evidence_rejected":True,
         "missing_feature_rejected":True,
         "resource":{"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,"peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}
    put_atomic(home/"controls.json",blob(out)+b"\n")
    print("controls",len(bad),checks,out["resource"])

if __name__=="__main__":controls(Path(sys.argv[1]))
