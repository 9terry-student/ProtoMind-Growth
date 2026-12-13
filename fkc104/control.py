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
from .operational.instrument import InstrumentBook as Notebook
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
                    need(node.level==1 and node.module in (None,"core","formation","inquiry","gap","answer","agenda","contrast","paired","history","scope","nested","planning","conditional","instrument","reconsider","sk_engine","verifier"),
                         "unexpected internal import")
                else:imports.add(node.module.split(".")[0])
    need(imports<=sys.stdlib_module_names,"external runtime import")
    for name in ("planning.py","nested.py","scope.py","sk_engine.py","verifier.py","formation.py","reconsider.py" ,"inquiry.py","gap.py","answer.py","agenda.py","contrast.py","paired.py","history.py"):
        need((PARENT/"operational"/name).read_bytes()==(ROOT/"operational"/name).read_bytes(),
             "operational mathematics or referral policy changed")
    s=(ROOT/"operational"/"conditional.py").read_text().replace("def survey(c,book,t,fit,continuation=False):","def survey(c,book,t,fit):").replace('phase="E"if continuation else ("survey"if t<=book.header["start"]+4 else book.mode)','phase="survey"if t<=book.header["start"]+4 else book.mode')
    need(s==(PARENT/"operational"/"conditional.py").read_text(),"changed conditional inference")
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
    docs,_=read(p,home,s);cp=docs["A"]["state"];book=cp["inquiry"]
    b=p["boundary"];state=cp["joint_review"]["seal"];end=p["periods"]
    restored=Notebook.restore(book,state,end)
    need(restored.export(state)==book and restored.tried,"prior specialist history missing")
    x=book["pages"][0];q0=x["plans"][0]
    need(x["period"]==b+1 and "probe"in q0 and "prediction"not in q0,"no actual instrumental assignment")
    bad=[]
    # Forgeries are made in separate memory. A first set checks the exact
    # original notebook validator. A second attacks the commitment itself.
    for name in ("anchor","clock","remove","reverse","prehistory","seal","source","assignment",
                 "binding","receipt","offer","support","alternative","choice","date","profile","known",
                 "segregation","observation","release","future","eligible","inventory","bypass",
                 "outside","signature","exclusion","state","hidden","prior_seal"):
        fake=dict(book,pages=list(book["pages"]),header=book["header"].copy())
        fake["pages"][0]=page=deepcopy(x)
        menu=page["search"]["instrument"];u=page["plans"][0];spec=u["probe"]
        a0,a1=spec["alternatives"]
        if name=="anchor":fake["header"]["anchor"]="0"*64
        elif name=="clock":page["period"]+=1
        elif name=="remove":fake["pages"].pop()
        elif name=="reverse":fake["pages"].reverse()
        elif name=="prehistory":
            fake["prior"]=deepcopy(book["prior"]);fake["prior"]["pages"][0]["period"]+=1
        elif name=="seal":fake["seal"]="f"*64
        elif name=="source":a0["proposal"]+="?"
        elif name=="assignment":a0["assignment"]=[]
        elif name=="binding":spec["value"]=-1
        elif name=="receipt":page["commitment"]="x"
        elif name=="offer":menu["work"]["digest"]="changed"
        elif name=="support":menu["review"]["cases"][0]["models"][0]["support"][0]+=1
        elif name=="alternative":spec["alternatives"].reverse()
        elif name=="choice":menu["work"]["slots"].pop()
        elif name=="date":spec["cut"]+=4
        elif name=="profile":spec["profiles"][0][2]^=1
        elif name=="known":a1["prediction"]=-1
        elif name=="segregation":fake["header"]["mode"]="E"
        elif name=="observation":page["trials"][0]["status"]="BRIDGE_AGREEMENT"
        elif name=="release":page["search"]["released"]=-1
        elif name=="future":page["rows_before"]+=1
        elif name=="eligible":menu["work"]["counts"]["reachable"]+=1
        elif name=="inventory":page["bank_before"]+=1
        elif name=="bypass":page["plans"].append({})
        elif name=="outside":u["actions"]=[999]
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
    from .probe_audit import dispatch,response
    c=ProtoMindCore.from_checkpoint(anchor(old,p)["final_checkpoint"])
    inspector=Independent("A",old,docs["A"],{})
    plans,test=dispatch(c,b+1,inspector,PriorEvidence(c))
    need(plans==x["plans"] and test==x["search"]["instrument"] and
         x["plans"]==docs["M"]["state"]["inquiry"]["pages"][0]["plans"],"pilot reconstruction")
    # Fully rehash a fake plan despite a fake future witness; never show it to
    # the actor. Independent rederivation must disagree, not just a stale hash.
    fake=deepcopy(book)
    forged=fake["pages"][0]["plans"][0]["probe"]["alternatives"][0]["task"]
    forged["operands"].append(x["rows_before"])
    tip=digest(fake["header"])
    for pg in fake["pages"]:
        pg["previous"]=tip
        pg["commitment"]=digest({k:v for k,v in pg.items()if k not in ("trials","commitment")})
        tip=digest(pg)
    fake["tip"]=tip;fake["seal"]=digest({k:v for k,v in fake.items()if k!="seal"})
    Notebook.restore(fake,state,end)
    need(plans!=fake["pages"][0]["plans"] and x["rows_before"]not in
         plans[0]["probe"]["alternatives"][0]["task"]["operands"],"unbacked future identity")
    # All attempts, including a no-result, are observed. A query with any
    # previous receipt cannot be a new planned physical call.
    hidden=tuple(q0["pair"])
    need(hidden not in c.app_cache,"pilot feature not missing")
    c.app_cache[hidden]=None
    reduced,_=dispatch(c,b+1,inspector,PriorEvidence(c))
    need(all(tuple(z["pair"])!=hidden for z in reduced),"unresolved call silently treated as missing")
    # Directly compare the full contingent profile and masked order, not only
    # its hash. Swapping reply, order or the counterpart of an actual choice
    # must be inconsistent with the pre-measurement commitment.
    follows=[];crossover=0
    for arm in ("A","M"):
        pp=docs[arm]["state"]["inquiry"]["pages"]
        for n,pg in enumerate(pp):
            if pg["period"]%4 not in (2,3):continue
            for q in pg["plans"]:
                if "task"not in q:continue
                origin=pp[(n//4)*4];link=q["link"];index=link["slot"]
                designated=origin["plans"][index]["probe"]["alternatives"]
                value=origin["trials"][index]["answer"]
                signs,ad=response(*(a["task"]["rule"]for a in designated),value)
                choice=(ad if arm=="A" else 0)^(n%4-1)
                def legal(o):
                    k=o["link"]
                    return (k["answer"]==value and k["signs"]==signs and k["choice"]==choice and
                            k["source"]==origin["commitment"] and k["adaptive"]==ad and
                            {z:v for z,v in o.items()if z!="link"}==designated[choice])
                need(legal(q),"unauthorized followup")
                for k,v in (("answer",-1),("choice",1-choice),("source","wrong"),("adaptive",1-ad),
                            ("signs",[signs[0]^1,signs[1]])):
                    changed=deepcopy(q);changed["link"][k]=v
                    need(not legal(changed),"accepted forged control "+k)
                need(not legal(dict(designated[1-choice],link=link)),"accepted target swap")
                follows.append([arm,pg["period"],index,choice]);crossover+=n%4==2
    need(follows and crossover,"untested follow-up")
    checks=0
    for mode in ("E","W","other"):
        try:Notebook(mode,b,"bad",old["inquiry"])
        except ValueError:checks+=1
        else:raise ValueError("unknown arm accepted")
    actor=Notebook("A",b,"bad",old["inquiry"]);actor.skeletons=[[1]]
    try:actor.begin(c,b+1)
    except ValueError:checks+=1
    else:raise ValueError("external actions accepted")
    need(len(bad)==30 and checks==4,"control coverage")
    out={"static":info,"tamper_cases":bad,"wrong_channels":checks,"changed_commitment_rejected":True,
         "notebook_control":suppression_control(b),"rehashed_field":"future_target_operand_row",
         "rehashed_evidence_rejected":True,"existing_unresolved_rejected":True,
         "contingent_followups":follows,"altered_decisions_rejected":len(follows)*6,
         "crossover":crossover,
         "resource":{"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,"peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}
    put_atomic(home/"controls.json",blob(out)+b"\n")
    print("controls",len(bad),checks,out["resource"])

if __name__=="__main__":controls(Path(sys.argv[1]))
