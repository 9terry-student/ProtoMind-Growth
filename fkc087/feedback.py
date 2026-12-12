"""Only for feedback rows whose direct full-tree normalization was censored.

Normalize individual *actual* ground subapplications before combining them. Every
raw pair gets a fresh equality check on both independently decoded children.
This is congruence, not a looser whole-tree budget or a new target interaction.
"""
from fkc045 import verify as V
from fkc047.observe import digest
from fkc053 import lambda_check as L
from fkc053.verify import need,kpair
from fkc070.bank import closed_receipt,closed_values
from fkc072.assay import verify_feedback,replay_rewrite,replay_tree
from fkc076.retrospective.bounded_beta import Referee


def account(p,ld,log,before,after,proof,counts):
    closed=closed_values(after)
    verified=verify_feedback(ld,log,before,after,proof,closed,counts)
    need(len(verified)==counts["proved_exact_native_feedback_rows"],"incorrect direct proof count")
    censored=counts["feedback_independent_normalization_unresolved"]
    need(counts["native_successful_feedback_rows"]==len(verified)+censored,"unaccounted feedback")
    if not censored:return []
    e=log["law_provenance"];s=before["online_law_snapshot"];ids=s["tool_eids"];values=L.tool_terms(after,ids)
    extra=[]
    for period,records in e["feedback"].items():
        for z in records:
            i,out=ld.pairs[z["fi"],z["ai"]]
            if i in verified:continue
            need(out==z["resolved_eid"],"incorrect output")
            rules=replay_rewrite(z,s);old=[]
            for j in rules:
                r=s["laws"][j];pair=[r["lhs"],r["rhs"]]
                need(L.opens(pair,values),"unresolved open premise")
                if V.tvars(V.T(pair[0]))|V.tvars(V.T(pair[1])):
                    k=kpair(pair)
                    if k in proof and proof[k]["period"]<=s["period"]:old.append(k)
            before_term,end_term=V.T(z["orig"]),V.T(z["rewritten"])
            left,right=set(),set();upper=e["periods"][period]["app"][1]
            need([replay_tree(t,ids,ld,i,left) for t in before_term]==[z["fi"],z["ai"]] and
                 replay_tree(end_term,ids,ld,upper if z["resolution_kind"]=="uncached_rewrite_exec" else i,right)==out,
                 "incorrect chronological operands")
            witnessed={}
            def descend(t):
                if type(t) is int:
                    need(values[t]==closed(ids[t]),"different closed name")
                    return ids[t],values[t]
                m,u=descend(t[0]);n,v=descend(t[1]);q,b=ld.pairs[m,n]
                row=closed_receipt(ld,q,closed)
                need(row==[q,m,n,b],"invalid subapplication")
                expected=closed(b)
                need(Referee(p["symbolic_limits"][1]).run(("A",u,v))==expected,"independent congruence failed")
                witnessed[q]=[row,digest(expected)]
                return b,expected
            need(descend(before_term)==descend(end_term)==(out,closed(out)) and
                 set(witnessed)==left|right|{i},"unproven ground row")
            extra.append({"index":i,"period":int(period),"actual_rules":list(rules),"trace_sha256":digest(z),
                          "older_open":old,"congruence":[witnessed[j] for j in sorted(witnessed)]})
            counts["feedback_with_earlier_actual_open_proof"]+=int(bool(old))
            counts["feedback_without_earlier_actual_open_proof"]+=int(not old)
            counts["proved_exact_native_feedback_rows"]+=1
    counts["feedback_proved_by_subapplication"]=len(extra)
    need(len({r["index"] for r in extra})==len(extra)==censored and
         counts["proved_exact_native_feedback_rows"]==counts["native_successful_feedback_rows"],"incomplete corroboration")
    return extra
