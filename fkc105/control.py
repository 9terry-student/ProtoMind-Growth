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
from .operational.naming import DemandBook as Notebook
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
                    need(node.level==1 and node.module in (None,"core","formation","inquiry","gap","answer","agenda","contrast","paired","history","scope","nested","planning","conditional","instrument","naming","reconsider","sk_engine","verifier"),
                         "unexpected internal import")
                else:imports.add(node.module.split(".")[0])
    need(imports<=sys.stdlib_module_names,"external runtime import")
    for name in ("planning.py","nested.py","scope.py","sk_engine.py","verifier.py","formation.py","reconsider.py",
                 "inquiry.py","gap.py","answer.py","agenda.py","contrast.py","paired.py","history.py","instrument.py","conditional.py"):
        before=(PARENT/"operational"/name).read_text()
        after=(ROOT/"operational"/name).read_text()
        if name in ("planning.py","nested.py","scope.py","conditional.py"):
            need(before.count("==36")==1,"unexpected alphabet change")
            before=before.replace("==36"," in (36,37)")
        if name=="instrument.py":
            before=before.replace('if book.mode=="A"else 0','if book.mode in ("A","Q","H")else 0')
        need(before==after,"operational mathematics or referral policy changed")
    late="""        late = self.notebook.nominee(period_num)
        if late is not None:
            if k_add or not self.cfg.expand or self.cfg.extract_mode != "compact_rel":
                raise ValueError("unmatched promotion")
            k_add = 1
"""
    narrow="""            if late is not None:
                if late not in cands:
                    raise ValueError("not an eligible discovered operation")
                cands = [late]
"""
    def neutral(path):
        code=(path/"operational"/"core.py").read_text()
        if path==ROOT:
            need(code.count(late)==1 and code.count(narrow)==1 and
                 "def _promote_tools(self, period_num, k_add):\n"+late in code and
                 "cands.sort(key=lambda e: (self.id_dl[e], e))\n"+narrow in code,
                 "not exactly the registered naming seam")
            code=code.replace(late,"").replace(narrow,"")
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
    restored=restored.replace("self._execution_replay.named.promote(self,period_num,k_add)","self._promote_tools(period_num, k_add)")
    clean="\n".join(l for l in restored.splitlines()if "self._execution_replay." not in l)
    need(ast.dump(ast.parse(clean))==ast.dump(ast.parse(base)) and len(restored.splitlines())==len(base.splitlines())+4,
         "replay changed stock execution")
    x=textwrap.dedent(inspect.getsource(ProtoMindCore.expand_equational_knowledge))
    y=inspect.getsource(shadow_expansion.expand_equational_knowledge)
    hook="        if enable_refutation_spec and rd == 1:\n            self._execution_replay.restrict(\n                refuted_cands, tool_eids, max_pat_size, seen, _is_joinable,\n                _test_cand, gate_counts[\"refutation_spec\"], rd_counts[\"refutation_spec\"],\n            )\n\n"
    need(y.count(hook)==1 and ast.dump(ast.parse(x))==ast.dump(ast.parse(y.replace(hook,""))),
         "replay changed expansion")
    return {"independent_shadow_stock_outside_hook":True,"imports":sorted(imports),"stock_loop_after_four_hooks_and_admission":True,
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

def emergency_budget():
    # Exhaust the two cheap prices by syntax, including costs on the left or
    # right. A failed receipt does not make a direct pair available again.
    from .name_audit import barrier
    leaves=[0,1,2,3];full={(a,b):None for a in leaves for b in leaves}
    full[2,3]=4;full[1,2]=2
    need(barrier(leaves,full)==(0,{0,1,2,3,4}),"unresolved direct pair")
    del full[1,0]
    need(barrier(leaves,full)==(1,{0,1,2,3,4}),"missing direct pair")
    expr={1:{0,1,2,3}}
    for size in (3,5,7,9):
        expr[size]=set()
        for i in range(1,size,2):
            j=size-i-1
            need(i<=3 or j<=3,"outside operands at price nine")
            for a in expr[i]:
                for b in expr[j]:
                    if full.get((a,b))is not None:expr[size].add(full[a,b])
    from .name_audit import install
    import types
    # Negative restrictions must stop before even touching a verifier.
    fake=types.SimpleNamespace(cfg=types.SimpleNamespace(expand=True,extract_mode="compact_rel"),
          discovered={0,1,2,4},actions=[0,1,2],id_rel=[True,True,True,True,False])
    for x in (0,1,2,3,4):
        try:install(fake,4,x)
        except ValueError:pass
        else:raise ValueError("illicit activation")
    return {"rejections":5,"cheap_reachability_bound":True,"null_distinguished_from_absent":True}

def seal(fake):
    tip=digest(fake["header"])
    for pg in fake["pages"]:
        pg["previous"]=tip
        pg["commitment"]=digest({k:v for k,v in pg.items()if k not in ("trials","commitment")})
        tip=digest(pg)
    fake["tip"]=tip;fake["seal"]=digest({k:v for k,v in fake.items()if k!="seal"})

def controls(home):
    start=process_time();wall=perf_counter();info=static();p=plan_for("pilot")
    s=p["seeds"][0];old,_,_=source(p,s)
    docs,receipt=read(p,home,s);cp=docs["Q"]["state"];book=cp["inquiry"]
    b=p["boundary"];state=cp["joint_review"]["seal"];end=p["periods"]
    restored=Notebook.restore(book,state,end)
    need(restored.export(state)==book and restored.tried,"prior specialist history missing")
    x=book["pages"][3];w=x["search"]["naming"]
    need(x["period"]==b+4 and not w["direct_missing"] and w["before"]==x["rows_before"],"no saturated docket")
    # Separate reconstruction was already completed and is bound to this exact pilot.
    reports={}
    for arm,doc in docs.items():
        f=home/"pilot-replay"/str(s)/(arm+".json")
        rr=json.loads(f.read_bytes())
        need(rr["binding"]==receipt and rr["final"]==doc["latest"] and rr["arm"]==arm,"wrong replay")
        reports[arm]=rr["selection"]["naming"]
    need(w==reports["Q"]["menu"] and
         docs["H"]["state"]["inquiry"]["pages"][3]["search"]["naming"]==reports["H"]["menu"] and
         all(v["admission"]["before"]==reports["A"]["admission"]["before"]for v in reports.values()),"calibration prestate")
    bad=[]
    # Original commitment/seal attack and, for each docket field, a rehashed
    # forged journal. A seal alone is NOT claimed as proof of legal selection.
    labels=("anchor","clock","remove","reverse","prehistory","seal","release","future","segregation","observation",
            "bypass","signature","exclusion","state","hidden","prior_seal","receipt")
    fields=("before","bank","current","direct_missing","direct_size","questions","exposures","openings","blocked",
            "conflicts","menu","selected","reasons")
    for name in labels+fields:
        fake=dict(book,pages=list(book["pages"]),header=book["header"].copy())
        fake["pages"][3]=page=deepcopy(x);menu=page["search"]["naming"]
        if name=="anchor":fake["header"]["anchor"]="0"*64
        elif name=="clock":page["period"]+=1
        elif name=="remove":fake["pages"].pop()
        elif name=="reverse":fake["pages"].reverse()
        elif name=="prehistory":
            fake["prior"]=deepcopy(book["prior"]);fake["prior"]["pages"][0]["period"]+=1
        elif name=="seal":fake["seal"]="f"*64
        elif name=="release":page["search"]["released"]=-1
        elif name=="future":page["rows_before"]+=1
        elif name=="segregation":fake["header"]["mode"]="A"
        elif name=="observation":page["trials"].append({"status":"bogus"})
        elif name=="bypass":page["plans"].append({})
        elif name=="signature":page["previous"]="0"*64
        elif name=="exclusion":fake["excluded"]=["not-an-exclusion"]
        elif name=="state":fake["state"]="0"*64
        elif name=="hidden":page["search"]["advice"]={}
        elif name=="prior_seal":fake["header"]["prior_seal"]="x"
        elif name=="receipt":page["commitment"]="x"
        else:menu[name]=-1
        try:Notebook.restore(fake,state,end)
        except (ValueError,KeyError,IndexError):bad.append(name)
        else:raise ValueError("accepted "+name)
    rehashed=[]
    for field in (*fields,"Q","H"):
        fake=deepcopy(book)
        forged=fake["pages"][3]["search"]["naming"];forged[field]=-1
        seal(fake);Notebook.restore(fake,state,end)
        need(forged!=reports["Q"]["menu"]and forged[field]!=w[field],"forgery not detected")
        rehashed.append(field)
    checks=0
    for mode in ("A","W","other"):
        try:Notebook(mode,b,"bad",old["inquiry"])
        except ValueError:checks+=1
        else:raise ValueError("unknown arm accepted")
    actor=Notebook("Q",b,"bad",old["inquiry"]);actor.skeletons=[[1]]
    try:actor.begin(None,b+1)
    except ValueError:checks+=1
    else:raise ValueError("external actions accepted")
    need(len(bad)==30 and checks==4,"control coverage")
    out={"static":info,"tamper_cases":bad,"wrong_channels":checks,"changed_commitment_rejected":True,
         "notebook_control":suppression_control(b),"barrier":emergency_budget(),
         "rehashed_inconsistent_with_observer":rehashed,
         "retention_identity":digest(w),"pressures":len(w["menu"]),
         "resource":{"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,"peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}
    put_atomic(home/"controls.json",blob(out)+b"\n")
    print("controls",len(bad),checks,out["resource"])

if __name__=="__main__":controls(Path(sys.argv[1]))
