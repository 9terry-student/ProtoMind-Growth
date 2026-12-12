"""Post hoc: did a missing exact online move also cost the observed result?
Never a source of labels or decisions for any learner. Read sealed data only.
"""
import argparse,gzip,json
from hashlib import sha256
from collections import Counter
from zipfile import ZipFile
from fkc046.run import blob
from fkc047.observe import digest
from fkc053.verify import need,raw,kpair
from fkc054.run import checksum
from fkc065.ground import Ledger
from fkc070.bank import closed_values,closed_receipt
from fkc076.retrospective.bounded_beta import Referee
from ..archive import put_atomic
from ..source import ROOT

def audit(z):
    s=z["seed"];receipt=z["binding"];pack=ROOT/"results"/receipt["name"]
    need(checksum(pack)==receipt["sha256"],"unbound capsule")
    actors={};rows=[];counts=Counter()
    with ZipFile(pack) as f:
        for m,a in (("C","R"),("N","observed"),("Q","Q")):
            n=f"{s}/{a}.json.gz";doc=f.read(n)
            need(sha256(doc).hexdigest()==receipt["members"][n],"changed arm")
            source=json.loads(gzip.decompress(doc));cp=source["cp"]["final_checkpoint"]
            ids={blob(k):j for j,k in enumerate(cp["id_key"])}
            need(len(ids)==len(cp["id_key"]),"duplicate local key")
            actors[m]=(cp,source["trace"],Ledger({z["period"]:cp},[z["period"]]),closed_values(cp),ids)
    for x in z["B"]["applications"]:
        for b,w in x["checks"].items():
            if w["status"]!="NO":continue
            a=x["actor"];p=x["epoch"];cp,_,ld,cl,_=actors[a]
            f,g,h=x["application"]
            need(ld.pairs[f,g]==(x["row"],h),"actor input not observed")
            closed_receipt(ld,x["row"],cl)
            alt,tape,other,val,keys=actors[b]
            vf,vg=(keys.get(blob(cp["id_key"][q]))for q in (f,g))
            pair=other.pairs.get((vf,vg));probe={}
            if pair is None:
                result="not_observed_same_pair"
            else:
                j,r=pair;cut=tape["law_provenance"]["periods"]
                t=next(q for q in range(1,z["period"]+1)if j<cut[str(q)]["app"][1])
                need(val(vf)==cl(f) and val(vg)==cl(g),"operands disagree")
                probe.update(row=j,t=t,answer=r,inputs=[vf,vg])
                records=[u for u in z["B"]["witnessed_feedback"][b] if u["row"]==j]
                probe["successful_online_records"]=records
                probe["period_counter_delta"]=cut[str(t)]["counter_delta"]
                if r is None:
                    result="no_answer_recorded"
                else:
                    closed_receipt(other,j,val)
                    need(Referee(100000).run(("A",val(vf),val(vg)))==val(r)==cl(h),"alternate answer")
                    probe["meaning"]=digest(val(r))
                    result="same_answer_same_period" if t==x["t"] else (
                           "same_answer_later" if t>x["t"] else "same_answer_earlier")
            relations=tape["relations"][str(p)];layers=relations["held_out"]
            laws=[]
            for k in dict.fromkeys(x["laws"]):
                if k in layers[0]:continue
                def membership(o):
                    return [i for i,g in enumerate(layers) if o in g]
                initial=[i for i,g in enumerate(relations["first_output"]) if any(raw(q)==k for q in g)]
                visits=[]
                for t in range(4,p+1,4):
                    part=tape["relations"][str(t)]
                    for y in part["visits"]:
                        if y["target"]!=k:continue
                        chosen={w:y[w] for w in ("epoch","action","target","pool","witness")}
                        proof=chosen["witness"];steps=[]
                        for d in proof.get("left",[])+proof.get("right",[]):
                            key=kpair([d["rule_lhs"],d["rule_rhs"]])
                            steps.append({"key":key,"membership_at_decision_boundary":membership(key)})
                        visits.append({"review":t,**chosen,"steps_at_boundary":steps})
                laws.append({"key":k,"native_at_boundary":initial,"held_at_boundary":membership(k),
                             "assessment_through_boundary":visits})
            counts[result]+=1
            rows.append({"seed":s,"actor":a,"other":b,"epoch":p,"usage":x["t"],
                         "raw_row":x["row"],"key":x["key"],"actor_input":x["application"],
                         "status":result,"other_response":probe,"actor_laws_missing_from_other":laws})
    return {"seed":s,"counts":dict(counts),"excluded_rows_by_comparator":rows}

if __name__=="__main__":
    arg=argparse.ArgumentParser();arg.add_argument("cohort",choices=("pilot","confirmatory"))
    c=arg.parse_args().cohort
    result=json.loads((ROOT/"results"/(c+"_verification.json")).read_bytes())
    need(result["complete"] and result["status"]=="PASSED","pending registered decisions")
    rows=[audit(r) for r in result["lineages"]]
    out={"cohort":c,"purpose":"Exploratory observation only: raw operand and answer availability",
         "scope":"One row for each actor application and comparator with a certified missing move. These are not independent votes. Actor C uses its verified paired R trace, N its verified observed trace.",
         "lineages":rows}
    put_atomic(ROOT/"retrospective"/(c+"_actual_alternatives.json"),blob(out)+b"\n")
    print(c,[(r["seed"],r["counts"]) for r in rows])
