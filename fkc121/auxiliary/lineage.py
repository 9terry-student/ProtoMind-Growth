"""Retrospective accounting of logged transitions only; no scientific rerun or additional gate.

Run after collection with /usr/bin/python3 -BS fkc121/auxiliary/lineage.py.
"""
import json
from collections import Counter
from hashlib import sha256
from pathlib import Path

def edge(z):
    return dict(at=z["at"], pair=z["pair"], returned=z["answer"], row=z["row"],
                physical=z["kind"], fresh=z["fresh"], program=z.get("program"),
                prediction_matches=bool(z["assembly"] and z["assembly"][1]==z["returned"]))

def describe(report):
    entries=report["histories"]["D"]["carry"]["episodes"]
    mentions={tuple(r["slot"]):r for r in entries}
    assert len(mentions)==len(entries)
    results={}
    # Physical receipts, including extension rows from an unrelated later cause.
    for lot in ("A","C"):
        picks=[r for r in entries if r["lot"]==lot]
        direct=[r for r in picks if r.get("immediate")]
        counts=Counter()
        for k in ("offered","declared_new","answered","immediate","weighted_immediate",
                  "active","application","binder_only","same_program_as_source",
                  "early_match","single_match","rival_match","no_voter","voter_miss",
                  "different_forecast","same_A_C_forecast","A_C_both_new","both_new_products","both_new_immediate","equal_word_products","extended",
                  "immediate_extension","delayed_extension","before_next_period",
                  "later_period","cross_review","left_extension","right_extension",
                  "extension_prediction_matches","extension_chosen_read",
                  "extension_chosen_chain","extension_known_third_program",
                  "extension_third_head","third_not_next_read","step1","step3","step5","step7"):
            counts[k]+=0
        counts["offered"]=len(picks)
        for r in picks:
            counts["step"+str(r["width"])]+=1
            counts["declared_new"]+=int(r["options"][lot]["candidate"])
            counts["answered"]+=int(bool(r.get("actual")))
            counts["A_C_both_new"]+=int(r["options"]["C"]["candidate"])
            same=r["options"]["A"]["forecast"]==r["options"]["C"]["forecast"]
            counts["same_A_C_forecast"]+=int(same)
            counts["both_new_products"]+=int(r["options"]["C"]["candidate"]and bool(r["products"]))
            counts["both_new_immediate"]+=int(r["options"]["C"]["candidate"]and bool(r.get("immediate")))
            counts["equal_word_products"]+=int(same and bool(r["products"]))
        pairs=Counter()
        programs=Counter()
        transitions=Counter()
        records=[]
        for r in direct:
            y=r["source_event"]; z=r["measurement"]; t=r["t"]; e=r["ep"]
            assert y["answer"]==z["pair"][1] and y["fresh"] and z["fresh"]
            assert y["direct"] and z["direct"] and r["hit"]
            pairs[tuple([y["pair"][0],z["pair"][0]])]+=1
            programs[z["program"]["signature"]]+=1
            counts["immediate"]+=1
            counts["weighted_immediate"]+=int(r["draw"]=="weighted")
            counts["application" if z["program"]["binary"] else "binder_only"]+=1
            counts["same_program_as_source"]+=int(y["program"]["signature"]==z["program"]["signature"])
            for name in r["correct"]:counts[name+"_match"]+=1
            counts["no_voter"]+=int(not r["voted"])
            counts["voter_miss"]+=int(r["voted"]!=[] and r["correct"]==[])
            counts["different_forecast"]+=int(bool(set(r["voted"])-set(r["correct"])))
            active=r["later"]
            further=[a for a in active if a["fresh"]]
            assert bool(further)==r["extension"]
            counts["active"]+=int(bool(active))
            counts["extended"]+=int(bool(further))
            record=dict(first=edge(y),second=edge(z),slot=r["slot"],width=r["width"],draw=r["draw"],
                        voted=r["voted"],correct=r["correct"],children=[])
            records.append(record)
            qualities=set()
            for a in further:
                q,j,k=a["at"]
                assert a["direct"] and z["answer"]in a["pair"] and a["row"]>z["row"]
                nxt=(q,j)==(t,e+1)
                qualities.add("immediate_extension"if nxt else"delayed_extension")
                qualities.add("before_next_period"if q==t else"later_period")
                if (q-1)//4>(t-1)//4:qualities.add("cross_review")
                if z["answer"]==a["pair"][0]:qualities.add("left_extension")
                if z["answer"]==a["pair"][1]:qualities.add("right_extension")
                th=edge(a)
                if th["prediction_matches"]:qualities.add("extension_prediction_matches")
                if th["program"]:qualities.add("extension_known_third_program")
                if th["pair"][0] not in (y["pair"][0],z["pair"][0]):qualities.add("extension_third_head")
                future=mentions.get((q,j),{})
                read=(future.get("chosen") in ("A","C") and
                      future["source_event"]["row"]==z["row"])
                chain=read and future.get("immediate") and future["measurement"]["row"]==a["row"]
                if read:
                    assert nxt
                    qualities.add("extension_chosen_read")
                    if chain:qualities.add("extension_chosen_chain")
                else:qualities.add("third_not_next_read")
                action=future["chosen"] if read else "no_matched_read_of_z"
                transitions[action]+=1
                record["children"].append({**th,"read_lot":action,"immediate_chain":bool(chain)})
            counts.update(qualities)
        assert counts["immediate"]==report["counts"]["immediate_"+lot]
        if lot=="A":assert counts["extended"]==report["counts"]["extension"]
        results[lot]=dict(counts=dict(counts),distinct_head_pairs=len(pairs),
                          distinct_second_signatures=len(programs),third_rows_by_next_read=dict(transitions),
                          chains=records)
    # Count maximal runs by actual row references, not coincidences of terms.
    direct=[r for r in entries if r.get("immediate")]
    child={r["source_event"]["row"]:r for r in direct}
    created={r["measurement"]["row"]for r in direct}
    assert len(child)==len(direct)==len(created)
    ladders=[]
    for r in direct:
        start=r["source_event"]
        if start["row"] in created:continue
        node=start
        trail=[edge(start)]
        lots,draws=[],[]
        while node["row"] in child:
            nxt=child[node["row"]]
            assert node["row"]==nxt["source_event"]["row"]and node["answer"]==nxt["measurement"]["pair"][1]
            assert nxt["slot"]==[node["at"][0],node["at"][1]+1]
            lots.append(nxt["lot"]);draws.append(nxt["draw"])
            node=nxt["measurement"]
            trail.append(edge(node))
        heads=[e["pair"][0]for e in trail]
        signatures={e["program"]["signature"] for e in trail}
        ladders.append(dict(labels="".join(lots),draws=draws,distinct_head_ids=len(set(heads)),
                             distinct_programs=len(signatures),ordered_creations=trail))
    assert sum(len(r["labels"])for r in ladders)==len(direct)
    ladders.sort(key=lambda r:(-len(r["labels"]),r["ordered_creations"][0]["row"]))
    return dict(seed=report["seed"],groups=results,maximal_ladders=ladders)

if __name__=="__main__":
    p=Path(__file__).resolve().parents[1]/"results"/"confirmatory_verification.json"
    b=p.read_bytes();d=json.loads(b)
    assert d["status"]=="ORIGINAL_LOG_CHECKED"and d["reproduced"]is False and d["complete"]
    rows=[describe(r)for r in d["lineages"]]
    print(json.dumps(dict(status="RETROSPECTIVE_ORIGINAL_LOG_ONLY",nonvoting=True,
          interpretation="Counts are distinct second links unless specified. Later child qualities can overlap. A charged read is credited only on exact earlier row and chosen lot, not mere episode coincidence. The absence of such a read is not an independent-control trajectory. Application/binder class refers to the recorded selected program, not a proof of extensional dependence.",
          source=dict(bytes=len(b),sha256=sha256(b).hexdigest()),rows=rows),
          separators=(",",":"),sort_keys=True))
