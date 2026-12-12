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
from .operational.answer import ReasonBook as Notebook
from .operational import ProtoMindCore as Model
from .choice_audit import PriorEvidence,reconstruct

def static():
    imports=set()
    for f in (ROOT/"operational").glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text())):
            if isinstance(node,ast.Import):imports.update(x.name.split(".")[0] for x in node.names)
            if isinstance(node,ast.ImportFrom):
                if node.level:
                    need(node.level==1 and node.module in (None,"core","formation","inquiry","gap","answer","reconsider","sk_engine","verifier"),
                         "unexpected internal import")
                else:imports.add(node.module.split(".")[0])
    need(imports<=sys.stdlib_module_names,"external runtime import")
    for name in ("sk_engine.py","verifier.py","formation.py","reconsider.py" ,"inquiry.py","gap.py"):
        need((PARENT/"operational"/name).read_bytes()==(ROOT/"operational"/name).read_bytes(),
             "operational mathematics or referral policy changed")
    def neutral(path):
        t=ast.parse((path/"operational"/"core.py").read_text())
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
    return {"imports":sorted(imports),"unaltered_reference_after_three_instrument_lines":True,
            "source":sha256(base.encode()).hexdigest()}

def controls(home):
    start=process_time();wall=perf_counter()
    info=static();p=plan_for("pilot");s=p["seeds"][0]
    old,_,_=source(p,s);model=Model.adopt(old,"U")
    docs,_=read(p,home,s);cp=docs["U"]["state"];book=cp["inquiry"]
    restored=Notebook.restore(book,cp["joint_review"]["seal"],p["periods"])
    need(restored.export(cp["joint_review"]["seal"])==book,"reading the real history failed")
    bad=[]
    for name in ("source","clock","order","remove","swap","answer","commitment","preference","dispute",
                 "exclusion","outside","future","changed_input","alias","trial","prehistory","menu","screen",
                 "premise","recoding","note","assignment","reasoned","external_evidence"):
        x=deepcopy(book);z=x["pages"][0];a=z["plans"][0];b=z["trials"][0]
        if name=="source":x["header"]["anchor"]="0"*64
        if name=="clock":z["period"]+=1
        if name=="order":z["plans"].append(a)
        if name=="remove":x["pages"].pop()
        if name=="swap":x["pages"].reverse()
        if name=="answer":b["answer"]=-1
        if name=="commitment":z["commitment"]="0"*64
        if name=="preference":a["prediction"]+=1
        if name=="dispute":b["status"]="UNREGISTERED"
        if name=="exclusion":x["excluded"].append("FORGED")
        if name=="outside":x["state"]="1"*64
        if name=="future":z["rows_before"]+=1
        if name=="changed_input":a["pair"][0]+=1
        if name=="alias":a["proposal"]+="X"
        if name=="trial":b["sampled"][0]+=1
        if name=="prehistory":x["prior"]["pages"][0]["commitment"]="a"*64
        if name=="menu":z["search"]["menu"]="b"*64
        if name=="screen":z["search"]["checks"][0]=["FORGED"]
        if name in ("premise","recoding","note","assignment","reasoned","external_evidence"):
            records=[e for g in x["pages"] for e in g["search"]["resolved"]]
            one=next(r for r in records if r["result"]["kind"]=="EXPLAIN")
            two=next(r for r in records if r["result"]["kind"]=="REUSE")
            if name=="premise":one["result"]["proof"]["parents"].append("unobserved")
            if name=="recoding":one["result"]["proof"]["branches"][0]["before"][0][1]+=1
            if name=="note":two["result"]["note"][0]+=10
            if name=="assignment":two["question"]["assignment"][0]+=1
            if name=="reasoned":two["result"]["answer"]+=1
            if name=="external_evidence":two["result"]["facts"].append([-1,-1,0])
        try:Notebook.restore(x,cp["joint_review"]["seal"],p["periods"])
        except ValueError:bad.append(name)
        else:raise ValueError("accepted "+name)
    noisy=deepcopy(book);noisy["pages"][0]["plans"][0]["prediction"]+=1
    earlier={r["child"]for g in old["joint_review"]["pages"]for r in g["receipts"]}
    actual,stat,_,_=reconstruct(model,p["boundary"]+1,earlier,set(old["inquiry"]["excluded"]),"U",PriorEvidence(model),{})
    need(stat==book["pages"][0]["search"] and actual==book["pages"][0]["plans"] and actual!=noisy["pages"][0]["plans"],
         "independent predictor failed on false proposal")
    # Valid local content hashes are not evidence of mathematical or chronological validity.
    from fkc047.observe import digest
    fake=deepcopy(book["pages"][0])
    fake["search"]["resolved"][0]["result"]["answer"]+=1
    fake["commitment"]=digest({k:v for k,v in fake.items()if k not in ("trials","commitment")})
    need(fake["search"]!=stat and fake["commitment"]!=book["pages"][0]["commitment"],"forged closed answer")
    concealed=deepcopy(model._online_endo_state.rep_tree)
    chosen=stat["resolved"][0]
    missing=chosen["result"]["proof"]["branches"][0]["before"][0][1]
    model._online_endo_state.rep_tree.pop(missing)
    _,alt,_,_=reconstruct(model,p["boundary"]+1,earlier,set(old["inquiry"]["excluded"]),"U",PriorEvidence(model),{})
    need(alt!=stat,"unsubstantiated recoding")
    model._online_endo_state.rep_tree=concealed
    checks=0
    for wrong in ("I","G","unknown"):
        try:Notebook(wrong,p["boundary"],"control",old["inquiry"])
        except ValueError:checks+=1
        else:raise ValueError("unexpected branch mode")
    detached=Notebook("U",p["boundary"],"probe",old["inquiry"]);detached.skeletons=[[1,1,0]]
    try:detached.begin(model,p["boundary"]+1)
    except ValueError:checks+=1
    else:raise ValueError("accepted outside choices")
    need(len(bad)==24 and checks==4,"negative case")
    out={"static":info,"tamper_cases":bad,"wrong_channels":checks,"changed_prediction_rejected":True,"rehashed_answer_rejected":True,"missing_operand_rejected":True,
         "resource":{"cpu_s":process_time()-start,"wall_s":perf_counter()-wall,"peak_kib":getrusage(RUSAGE_SELF).ru_maxrss}}
    put_atomic(home/"controls.json",blob(out)+b"\n")
    print("controls",len(bad),checks,out["resource"])

if __name__=="__main__":controls(Path(sys.argv[1]))
