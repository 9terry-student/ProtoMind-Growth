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
from .operational.scope import ScopeBook as Notebook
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
                    need(node.level==1 and node.module in (None,"core","formation","inquiry","gap","answer","agenda","contrast","paired","history","scope","reconsider","sk_engine","verifier"),
                         "unexpected internal import")
                else:imports.add(node.module.split(".")[0])
    need(imports<=sys.stdlib_module_names,"external runtime import")
    for name in ("sk_engine.py","verifier.py","formation.py","reconsider.py" ,"inquiry.py","gap.py","answer.py","agenda.py","contrast.py","paired.py","history.py"):
        need((PARENT/"operational"/name).read_bytes()==(ROOT/"operational"/name).read_bytes(),
             "operational mathematics or referral policy changed")
    def neutral(path):
        code=(path/"operational"/"core.py").read_text()
        if path==ROOT:
            for fragment in ["            if enable_refutation_spec and rd == 1:\n                from .scope import try_images\n                self.scope_attempts = try_images(\n                    refuted_cands, tool_eids, max_pat_size, seen, _is_joinable, _test_cand,\n                    gate_counts[\"refutation_spec\"], rd_counts[\"refutation_spec\"],\n                )\n\n","        exp_kw[\"refuted_cands\"].extend(core.notebook.schedule(period_num))\n"]:
                need(code.count(fragment)==1,"unapproved scope hook")
                code=code.replace(fragment,"")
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
    docs,_=read(p,home,s);cp=docs["R"]["state"];book=cp["inquiry"]
    b=p["boundary"];t=b+4;state=cp["joint_review"]["seal"]
    restored=Notebook.restore(book,state,p["periods"])
    need(restored.export(state)==book and restored.tried,"missing real pilot receipts")
    x=book["pages"][3];d=x["search"]["ranges"]
    need(x["period"]==t and d["menu"],"no first-period calibration witness")
    bad=[]
    for name in ("anchor","clock","remove","reverse","prehistory","seal","source","assignment",
                 "head","receipt","offer","support","alternative","choice","date","positive","negative",
                 "segregation","counterexample","release","future","eligible","inventory","bypass",
                 "outside","signature","exclusion","state","hidden","prior_seal"):
        fake=deepcopy(book);page=fake["pages"][3];menu=page["search"]["ranges"];u=menu["menu"][0]
        if name=="anchor":fake["header"]["anchor"]="0"*64
        elif name=="clock":page["period"]+=1
        elif name=="remove":fake["pages"].pop()
        elif name=="reverse":fake["pages"].reverse()
        elif name=="prehistory":fake["prior"]["pages"][0]["period"]+=1
        elif name=="seal":fake["seal"]="f"*64
        elif name=="source":u["parent"]+="?"
        elif name=="assignment":u["challenge"][-1]+=1
        elif name=="head":u["menu"][0]["head"]=-1
        elif name=="receipt":page["commitment"]="x"
        elif name=="offer":menu["menu"].append(deepcopy(u))
        elif name=="support":u["positives"].pop()
        elif name=="alternative":u["menu"].pop()
        elif name=="choice":u["choices"]["B"]=-1
        elif name=="date":u["challenge"][0]+=1
        elif name=="positive":u["positives"][0][1]+=1
        elif name=="negative":u["contradictions"][0][1]+=1
        elif name=="segregation":u["choices"]["R"]=-1
        elif name=="counterexample":u["challenge"][2]=-1
        elif name=="release":page["search"]["released"]=-1
        elif name=="future":page["rows_before"]+=1
        elif name=="eligible":menu["counts"]["heads_examined"]+=2
        elif name=="inventory":page["bank_before"]+=1
        elif name=="bypass":page["plans"].append({})
        elif name=="outside":u["terms"][0]="external"
        elif name=="signature":page["previous"]="0"*64
        elif name=="exclusion":fake["excluded"]=[]
        elif name=="state":fake["state"]="0"*64
        elif name=="hidden":fake["pages"][2]["search"]["advice"]={}
        elif name=="prior_seal":fake["header"]["prior_seal"]="x"
        try:Notebook.restore(fake,state,p["periods"])
        except ValueError:bad.append(name)
        else:raise ValueError("accepted "+name)
    ids=cp["online_theory"]["teids"]
    def actors():
        rows=cp["app_cache"][:x["rows_before"]]
        return SimpleNamespace(app_cache={(a,f):r for a,f,r in rows},id_key=cp["id_key"][:x["bank_before"]],
            cfg=SimpleNamespace(seed=s),online_theory=SimpleNamespace(teids=ids),actions=[None,None,*ids])
    failed=E.history(old["inquiry"])
    for pg in book["pages"][:3]:E.record(pg,failed)
    test=actors();recovered=E.docket(test,t,failed,set())
    need(d==recovered==docs["B"]["state"]["inquiry"]["pages"][3]["search"]["ranges"],"inconsistent menu")
    fake=deepcopy(book)
    fake["pages"][3]["search"]["ranges"]["menu"][0]["positives"][0][1]+=1
    tip=digest(fake["header"])
    for page in fake["pages"]:
        page["previous"]=tip
        page["commitment"]=digest({k:v for k,v in page.items()if k not in ("trials","commitment")})
        tip=digest(page)
    fake["tip"]=tip;fake["seal"]=digest({k:v for k,v in fake.items()if k!="seal"})
    Notebook.restore(fake,state,p["periods"])
    need(fake["pages"][3]["search"]["ranges"]!=recovered,"forged signed receipt accepted")
    row=d["menu"][0]["challenge"][2]
    a,f,z=cp["app_cache"][row]
    need(test.app_cache.pop((a,f))==z,"wrong empirical removal")
    try:alt=E.docket(test,t,failed,set())
    except (KeyError,AssertionError,ValueError):alt=None
    need(alt!=d,"rejected witness is not traceable")
    checks=0
    for mode in ("A","P","other"):
        try:Notebook(mode,b,"bad",old["inquiry"])
        except ValueError:checks+=1
        else:raise ValueError("unknown arm accepted")
    actor=Notebook("R",b,"bad",old["inquiry"]);actor.skeletons=[[1]]
    try:actor.begin(actors(),b+1)
    except ValueError:checks+=1
    else:raise ValueError("external actions accepted")
    need(len(bad)==30 and checks==4,"control coverage")
    out={"static":info,"tamper_cases":bad,"wrong_channels":checks,"changed_commitment_rejected":True,
         "rehashed_evidence_rejected":True,"missing_operand_rejected":True,
         "resource":{"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,"peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}
    put_atomic(home/"controls.json",blob(out)+b"\n")
    print("controls",len(bad),checks,out["resource"])

if __name__=="__main__":controls(Path(sys.argv[1]))
