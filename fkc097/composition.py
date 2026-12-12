"""Supplemental verification ONLY. The registered direct limit, including its failure, is unchanged."""
from hashlib import sha256
from pathlib import Path
from time import process_time,perf_counter
from fkc053 import lambda_check as L
from fkc053.verify import need,raw
from fkc070.bank import closed_receipt
from fkc076.retrospective.bounded_beta import Referee
from fkc045 import verify as V
from .source import ROOT
from .archive import put_atomic

ORIGINAL_LOG="a1d1af27d3bb7f85955f3ef68cf4d195b91430cfcdd55929856cca16b219c264"
SPLIT="((15,(17,v0)),v1)==(v0,(v0,v1))"

def seal(home):
    message=(home/"logs"/"confirmatory-both-92153").read_bytes()
    need(sha256(message).hexdigest()==ORIGINAL_LOG and
         message.endswith(b"AssertionError: independent lambda bound reached\n"),"changed bound outcome")
    # Keep interpreter trace and its exact raw digest without publishing a machine path.
    text=message.replace((str(ROOT.parent)+"/").encode(),b"")
    put_atomic(ROOT/"results"/"92153_initial_assessor.log",text)
    expected=(ROOT/"score.py").read_text()
    original="        _,a,b,c=closed_receipt(ld,i,closed)"
    replacement="        from .composition import receipt\n        _,a,b,c=receipt(ld,i,closed,doc,verified)"
    need(expected.count(original)==1 and expected.replace(original,replacement).strip()==
         (ROOT/"supplemental_score.py").read_text().strip(),"a score or endpoint changed")
    return {"initial_log_sha256":ORIGINAL_LOG,"initial_log_bytes":len(message),
            "path_redacted_sha256":sha256(text).hexdigest(),
            "locked_score":sha256((ROOT/"score.py").read_bytes()).hexdigest(),
            "supplemental_score":sha256((ROOT/"supplemental_score.py").read_bytes()).hexdigest(),
            "composition":sha256(Path(__file__).read_bytes()).hexdigest()}

def receipt(ld,i,closed,doc,verified):
    try:return closed_receipt(ld,i,closed)
    except AssertionError as e:
        if str(e)!="independent lambda bound reached":raise
    start=process_time();clock=perf_counter()
    need((doc["arm"],doc["seed"],i)==("F",92153,28079) and
         list(ld.rows[i])==[2524,203,203] and "composition"not in verified,
         "not the one recorded bounded ordinary application")
    cp=doc["state"];q=cp["joint_review"]["pages"];ids=cp["online_theory"]["teids"]
    hit,=[z for z in doc["feedback"]["126"]if (z["fi"],z["ai"])==(2524,203)]
    need(hit["resolution_kind"]=="cached_shortcut" and hit["resolved_eid"]==203 and
         hit["snapshot_idx"]==30 and len(hit["trace"])==1,"not an ordinary cached shortcut")
    step=hit["trace"][0];entry=verified["snapshots"]["30"]["laws"][step["law_idx"]]
    need(step=={"direction":"fwd","law_idx":428,"path":[],"subst":{"0":30,"1":23}}
         and raw(entry)==SPLIT and q[27]["receipts"][47]["child"]==SPLIT
         and SPLIT in q[27]["held"][0] and SPLIT in q[30]["held"][0],"pre-existing role")
    need(all(r["pair"]!=[2524,203]for page in cp["inquiry"]["pages"]for r in page["plans"])
         and not any(z["row"]==i for z in verified["selection"]["execution"]),"trial or directed pair")
    need(all(r.get("after",r["before"])<=28029 for page in cp["inquiry"]["pages"]if page["period"]==126
             for r in page["trials"]),"post-prefix chronology")
    tools=L.tool_terms(cp,ids);names=[ids[j]for j in [15,17,30,23]]
    need(names==[657,27,610,203],"incorrect symbols")
    a,b=V.parse_key(SPLIT)
    sub={0:30,1:23}
    need([V.J(V.subst(u,sub))for u in (a,b)]==[hit["orig"],hit["rewritten"]],"ground substitution")
    left,right=[L.lower(e,tools)for e in (entry["lhs"],entry["rhs"])]
    l,r=L.norm(left),L.norm(right)
    need(l==r and l==Referee(5000000).full(left)==Referee(5000000).full(right),
         "the earlier open lemma failed independent normalization")
    leaves=[]
    for j,expected in ((4920,[27,610,1706]),(28078,[657,1706,2524]),(3499,[610,203,203])):
        need(j<i and list(ld.rows[j])==expected,"missing earlier root operand")
        row=closed_receipt(ld,j,closed);leaves.append(row)
        _,f,x,y=row
        need(Referee(5000000).run(("A",closed(f),closed(x)))==closed(y),"ground premise")
    # Congruence + the actual open step: (15 (17 30)) 23 = 30 (30 23).
    # The first two rows identify the left operands, and the last row is used twice.
    rhs=L.norm(("A",tools[30],L.norm(("A",tools[30],tools[23]))))
    need(rhs==closed(203) and L.norm(("A",closed(610),closed(203)))==rhs,
         "earlier cached answer does not establish both RHS calls")
    referee=Referee(5000000)
    need(referee.run(("A",closed(2524),closed(203)))==rhs,"second direct independent proof")
    verified["composition"]={"arm":"F","period":126,"row":i,"application":list(ld.rows[i]),
          "original_gate":"DIRECT_LAMBDA_LIMIT_AT_6000_NOT_PASSED","direct_trial":False,
          "earlier_receipt":[112,47],"learner_rule":SPLIT,"open_normal":l,"actual":hit,
          "operands_and_rhs":leaves,"right_value":rhs,"right_final_row_used_twice":3499,
          "second_direct_budget":5000000,"second_direct_used":5000000-referee.left,
          "first_split_proof":"same 6000 limit on open lemma and each verified closed premise; exact substitution",
          "cpu_s_after_limit":process_time()-start,"wall_s_after_limit":perf_counter()-clock}
    return [i,*ld.rows[i]]
