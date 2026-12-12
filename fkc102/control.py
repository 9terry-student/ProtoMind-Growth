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
from .operational.planning import PlanBook as Notebook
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
                    need(node.level==1 and node.module in (None,"core","formation","inquiry","gap","answer","agenda","contrast","paired","history","scope","nested","planning","reconsider","sk_engine","verifier"),
                         "unexpected internal import")
                else:imports.add(node.module.split(".")[0])
    need(imports<=sys.stdlib_module_names,"external runtime import")
    for name in ("nested.py","scope.py","sk_engine.py","verifier.py","formation.py","reconsider.py" ,"inquiry.py","gap.py","answer.py","agenda.py","contrast.py","paired.py","history.py"):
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

def controls(home):
    start=process_time();wall=perf_counter();info=static();p=plan_for("pilot")
    s=p["seeds"][0];old,_,_=source(p,s)
    docs,_=read(p,home,s);cp=docs["W"]["state"];book=cp["inquiry"]
    b=p["boundary"];state=cp["joint_review"]["seal"];end=p["periods"]
    restored=Notebook.restore(book,state,end)
    need(restored.export(state)==book and restored.tried,"prior specialist history missing")
    x=book["pages"][0];q0=x["plans"][0]
    need(x["period"]==b+1 and "bridge"in q0,"no treatment control in pilot")
    bad=[]
    for name in ("anchor","clock","remove","reverse","prehistory","seal","source","assignment",
                 "binding","receipt","offer","support","alternative","choice","date","positive","negative",
                 "segregation","counterexample","release","future","eligible","inventory","bypass",
                 "outside","signature","exclusion","state","hidden","prior_seal"):
        fake=deepcopy(book);page=fake["pages"][0];menu=page["search"]["planning"]
        u=page["plans"][0]
        if name=="anchor":fake["header"]["anchor"]="0"*64
        elif name=="clock":page["period"]+=1
        elif name=="remove":fake["pages"].pop()
        elif name=="reverse":fake["pages"].reverse()
        elif name=="prehistory":fake["prior"]["pages"][0]["period"]+=1
        elif name=="seal":fake["seal"]="f"*64
        elif name=="source":u["proposal"]+="?"
        elif name=="assignment":u["assignment"]=[]
        elif name=="binding":u["bridge"]["input"]=-1
        elif name=="receipt":page["commitment"]="x"
        elif name=="offer":menu["ordered"].append([])
        elif name=="support":u["support"]+=1
        elif name=="alternative":u["bridge"]["cache_only"]=[]
        elif name=="choice":menu["selected"].pop()
        elif name=="date":u["bridge"]["route"][0][-1].append(1)
        elif name=="positive":u["bridge"]["old_agreement"][1]=-1
        elif name=="negative":u["prediction"]=-1
        elif name=="segregation":fake["header"]["mode"]="M"
        elif name=="counterexample":page["trials"][0]["status"]="BRIDGE_AGREEMENT"
        elif name=="release":page["search"]["released"]=-1
        elif name=="future":page["rows_before"]+=1
        elif name=="eligible":menu["tally"]["screened"]+=1
        elif name=="inventory":page["bank_before"]+=1
        elif name=="bypass":page["plans"].append({})
        elif name=="outside":u["bridge"]["route"][0][0]="external"
        elif name=="signature":page["previous"]="0"*64
        elif name=="exclusion":fake["excluded"]=[]
        elif name=="state":fake["state"]="0"*64
        elif name=="hidden":page["search"]["advice"]={}
        elif name=="prior_seal":fake["header"]["prior_seal"]="x"
        try:Notebook.restore(fake,state,end)
        except (ValueError,KeyError,IndexError):bad.append(name)
        else:raise ValueError("accepted "+name)
    from .replay import anchor
    from .choice_audit import Independent,PriorEvidence,respond
    from .plan_audit import rebuild
    c=ProtoMindCore.from_checkpoint(anchor(old,p)["final_checkpoint"])
    inspector=Independent("W",old,docs["W"],{})
    args=c,b+1,inspector.born,inspector.avoid
    store=PriorEvidence(c)
    ordinary=respond(*args,"A",store,inspector.notes,inspector.visited)[0]
    plans,search,extra=rebuild(*args,inspector.visited,store,inspector.notes,{},"W",ordinary)
    need(plans==x["plans"] and search==x["search"]["planning"] and
         x["plans"]==docs["M"]["state"]["inquiry"]["pages"][0]["plans"],"pilot reconstruction")
    fake=deepcopy(book)
    forged=fake["pages"][0]["plans"][0]["bridge"]
    original=forged["binding"][0];forged["binding"][0]=x["rows_before"]
    tip=digest(fake["header"])
    for pg in fake["pages"]:
        pg["previous"]=tip
        pg["commitment"]=digest({k:v for k,v in pg.items()if k not in ("trials","commitment")})
        tip=digest(pg)
    fake["tip"]=tip;fake["seal"]=digest({k:v for k,v in fake.items()if k!="seal"})
    Notebook.restore(fake,state,end)
    need(plans!=fake["pages"][0]["plans"] and plans[0]["bridge"]["binding"][0]==original<x["rows_before"],
         "unbacked future identity")
    pair=list(c.app_cache)[original]
    need(c.app_cache[pair]is not None,"unwitnessed operand")
    c.app_cache[pair]=None
    from .choice_audit import flatten,work
    need(work(flatten(E.V.T(plans[0]["assignment"][0])),c)[0]!="cached","binding loss invisible")
    checks=0
    for mode in ("J","D","other"):
        try:Notebook(mode,b,"bad",old["inquiry"])
        except ValueError:checks+=1
        else:raise ValueError("unknown arm accepted")
    actor=Notebook("W",b,"bad",old["inquiry"]);actor.skeletons=[[1]]
    try:actor.begin(c,b+1)
    except ValueError:checks+=1
    else:raise ValueError("external actions accepted")
    need(len(bad)==30 and checks==4,"control coverage")
    out={"static":info,"tamper_cases":bad,"wrong_channels":checks,"changed_commitment_rejected":True,
         "rehashed_field":"future_input_identity_receipt","rehashed_evidence_rejected":True,"missing_operand_rejected":True,
         "resource":{"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,"peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}
    put_atomic(home/"controls.json",blob(out)+b"\n")
    print("controls",len(bad),checks,out["resource"])

if __name__=="__main__":controls(Path(sys.argv[1]))
