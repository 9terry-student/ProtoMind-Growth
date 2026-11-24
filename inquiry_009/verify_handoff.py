"""Read-only handoff audit of collected 009 evidence. Does not import or run learners."""
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys
from statistics import mean

from inquiry_008.world import RepresentationWorld
from inquiry_008.replay import generate_sealed_experience_stream
from world_discovery_b.record import digest, verified_records
from world_discovery_b.run import write_new
from world_discovery_b.worlds import stream


def read(p):
    return json.loads(p.read_bytes())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def score(grid, panel, sealed):
    brier, log = [], []
    for c in sealed:
        for a, cell in enumerate(panel[c]):
            p = min(max(float(grid[c][a]), 1e-6), 1-1e-6)
            y = cell["ones"] / cell["draws"]
            brier.append(y*(1-p)**2 + (1-y)*p**2)
            log.append(-y*math.log(p)-(1-y)*math.log(1-p))
    return mean(brier),mean(log)


def one_run(path, tag, world, arm, receipt, contract, panel, expected, seal):
    j = path/f"{tag}.jsonl"
    check(sha256(j.read_bytes()).hexdigest()==receipt["journal_sha256"]==seal, f"file hash {tag}")
    settings, outcomes = stream(world.ident,"di9-live-setup"),stream(world.ident,"di9-live-outcome")
    events, exposure, growth, terminal = [], [[] for _ in range(4)], None, None
    costs = Counter()
    checkpoints = []
    it = iter(verified_records(j))
    init = next(it)
    check(init["kind"]=="init" and init["payload"]["world"]==world.ident and init["payload"]["arm"]==arm and
          init["payload"]["max_actions"]==1024, f"cold init {tag}")
    final = None
    n = 0
    stopped = False
    cp_grid = (256,512,768,1024)

    def get(kind):
        row = next(it)
        check(row["kind"]==kind, f"expected {kind} in {tag}")
        return row

    for row in it:
        k, b = row["kind"],row["payload"]
        if k=="design_lock":
            check(not stopped and final is None and int(b["index"])==n, f"intent chronology {tag}")
            if b["done"]:
                check(b["setup_cost"]==b["probe_cost"]==b["action_cost"]==0, f"end cost {tag}")
                stopped=True
                continue
            c = b["commands"]
            prepaid = 1+sum(c)
            check(b["setup_cost"]==prepaid and costs["setup"]+costs["probe"]+prepaid+1<=1024,
                  f"action cap {tag}")
            setup=get("setup_observation")
            x=world.setup(c,settings)
            check(setup["payload"]=={"design_lock":row["sha256"], **x},f"setup replay {tag}")
            q=get("prediction_lock")
            p=q["payload"]
            check(p["design_lock"]==row["sha256"] and p["action"]==b["probe"] and
                  p["realized_idx"]==x["realized_idx"] and p["context"]==x["realized"] and
                  p["sealed_blocked"]==x["sealed_blocked"],f"prediction custody {tag}")
            y=get("probe_observation")
            z=get("update")
            check(y["payload"]["prediction_lock"]==z["payload"]["prediction_lock"]==q["sha256"],
                  f"causal lock links {tag}")
            if x["realized_idx"] in world.sealed_set:
                check(x["sealed_blocked"] and y["payload"]["bit"] is None and
                      y["payload"]["status"]=="SEALED_BLOCKED",f"sealed exposure {tag}")
                costs["blocked"]+=1
                costs["blocked_setup"]+=prepaid
            else:
                bit=world.outcome(x["realized"],b["probe"],outcomes,used_actions=costs["setup"]+costs["probe"])
                check(y["payload"]["bit"]==bit and y["payload"]["status"]=="OBSERVED",f"outcome replay {tag}")
                exposure[b["probe"]].append([x["realized_idx"],bit])
                costs["probe"]+=1
            costs["setup"]+=prepaid
            check(z["payload"]["used_actions"]==costs["setup"]+costs["probe"], f"worker budget {tag}")
            events.append([b["commands"], b["target_idx"],p["action"],x,y["payload"]["bit"]])
            n+=1
        elif k=="checkpoint_readout":
            checkpoints.append(b["checkpoint_actions"])
            stored=expected["checkpoint_scores"][str(b["checkpoint_actions"])]
            bs,ll=score(b["forecasts"],panel,world.sealed_contexts)
            check(math.isclose(bs,stored["sealed_brier"],abs_tol=1e-13) and
                  math.isclose(ll,stored["sealed_log_loss"],abs_tol=1e-13),f"checkpoint score {tag}")
        elif k=="final_readout":
            final=b
        elif k=="finish_summary":
            growth=b.get("growth_export")
            check(final is not None and b["storage"]==receipt["final_storage"], f"storage receipt {tag}")
            terminal=row["sha256"]
            check(next(it,None) is None, f"post-terminal events {tag}")
            break
        else:
            raise ValueError(f"unexpected record {k} {tag}")
    check(tuple(checkpoints)==cp_grid and terminal==receipt["terminal_hash"] and
          costs["setup"]==receipt["used_setup_actions"] and costs["probe"]==receipt["used_probe_actions"] and
          costs["blocked"]==receipt["sealed_holdout_attempts"] and costs["blocked_setup"]==receipt["sealed_blocked_wasted_actions"] and
          costs["setup"]+costs["probe"]==receipt["used_total_actions"],f"terminal/resource receipts {tag}")
    bs,ll=score(final["forecasts"],panel,world.sealed_contexts)
    cbs,cll=score(final.get("consolidated_forecasts",final["forecasts"]),panel,world.sealed_contexts)
    frozen=expected["final_scores"]["shared_sealed_holdout"]
    check(all(math.isclose(a,b,abs_tol=1e-13) for a,b in
              [(bs,frozen["brier"]),(ll,frozen["log_loss"]),(cbs,expected["consolidated_only_sealed_brier"]),
               (cll,expected["consolidated_only_sealed_log_loss"])]),f"independent panel score {tag}")
    resolutions=Counter()
    null_cases=[]
    if growth is not None:
        check(growth["all_obs_by_action"]==exposure,f"growth training data {tag}")
        created={}
        def retains(node, proposal):
            return not node["is_leaf"] and (
                node.get("proposal_id")==proposal or retains(node["left"],proposal) or retains(node["right"],proposal)
            )
        disc=set(world.discoverable_actions())
        legacy_audit={p["proposal_id"]:p for p in expected["growth_audit"]["proposal_audits"]}
        for node in growth["genealogy"]:
            typ=node["event"]
            if typ=="PROVISIONAL_CREATED":
                i=node["proposal_id"]
                check(i not in created and set(node["locked_hi_group"]).isdisjoint(node["locked_lo_group"]),
                      f"branch grouping {tag}")
                created[i]=node
            if typ=="REJECTED":
                resolutions[node["gate_stat"].get("reason","other_explicit_rejection")]+=1
            if typ=="CONSOLIDATED":
                curr=created[node["proposal_id"]]
                check(curr["step"]<node["step"] and curr["features"]==node["features"],f"proposal lock {tag}")
                action=node["action"]
                if not retains(growth["trees"][action],node["proposal_id"]):
                    resolutions["retired_proposal_baseline_checked"]+=1
                    expected_gain=mean((0.5-panel[c][action]["truth"])**2-
                                       (node["post_consolidated_preds"][c]-panel[c][action]["truth"])**2
                                       for c in world.sealed_contexts)
                    audited_false=world.family=="iid_null" or action not in disc or expected_gain<=-0.002
                    if audited_false!=legacy_audit[node["proposal_id"]]["is_false_approval"]:
                        resolutions["retired_false_classification_changed"]+=1
                stat=node["gate_stat"]
                if node["gate_mode"]=="e_process":
                    gate=contract["growth"]["e_process_gate"]
                    check(stat["log_e"]>=gate["log_e_approve"] and node["post_total"]>=gate["min_post_obs"]
                          and stat["min_locked_group_obs"]>=gate["min_per_group"],f"gate values {tag}")
                if world.family=="iid_null":
                    null_cases.append({"tag":tag,"proposal_id":node["proposal_id"],"log_e":stat.get("log_e"),
                                       "post_total":node["post_total"],"gate":node["gate_mode"]})
            if typ=="CONCEPT_REGISTERED":
                resolutions["registrations"]+=1
        resolutions["active_at_end"]=sum(map(len,growth["active_provisional"]))
        resolutions["created"]=len(created)
        g=expected["growth_audit"]
        resolutions["rejected_total"]=g["independent_proposals_rejected"]
        resolutions["storage_rejected_total"]=receipt["final_storage"]["independent_proposals_rejected"]
        resolutions["closed_without_explicit_rejected_event"]=(
            resolutions["storage_rejected_total"]-resolutions["rejected_total"])
        resolutions["automatic_closures"]=g["independent_proposals_rejected"]-sum(
            count for label,count in resolutions.items() if label.startswith(("EPROC_","LEGACY_")) or label=="other_explicit_rejection")
    return {"trace":digest(events),"costs":dict(costs),"scores":[bs,ll,cbs,cll],"resolutions":dict(resolutions),
            "null_cases":null_cases}


def main(path, output):
    m=read(path/"manifest.json")
    c=read(path/"collection.json")
    e=read(path/"evaluation.json")
    r=read(path/"replay_results.json")
    contract=m["contract"]
    check(c["status"]=="COLLECTED" and sha256((path/"manifest.json").read_bytes()).hexdigest()==c["manifest_sha"] and
          sha256((path/"replay_results.json").read_bytes()).hexdigest()==c["replay_sha"],"collection seal")
    check(m["commit"]=="bbe6bcf2b667bd52fd50df682dd30e857aa6ed21" and len(m["worlds"])==28,"precommit")
    for name, checksum in m["sha256_lf"].items():
        blob=subprocess.check_output(["git","show",f'{m["commit"]}:{name}'])
        check(sha256(blob.replace(b"\r\n",b"\n")).hexdigest()==checksum and
              Path(name).read_bytes().replace(b"\r\n",b"\n")==blob.replace(b"\r\n",b"\n"),f"source {name}")
    check(contract==read(Path("inquiry_009/contract.json")), "contract bytes")
    tags={f'{w["ident"]}.{arm}' for w in m["worlds"] for arm in contract["online_arms"]}
    check(len(tags)==252 and tags==set(c["journal_sha"]) and {x.stem for x in path.glob("*.jsonl")}==tags and
          {x.name[:-14] for x in path.glob("*.resource.json")}==tags,"complete roster")
    rows, identity, nulls = {},{},[]
    by_arm={arm:Counter() for arm in contract["online_arms"]}
    totals=Counter()
    for row in m["worlds"]:
        id=row["ident"]
        world=RepresentationWorld.generate(row["family"],id,contract["world_spec"])
        check(list(world.sealed_contexts)==row["sealed_contexts"] and len(world.sealed_contexts)*4==64, f"panel {id}")
        panel=world.sealed_holdout_panel(draws=contract["holdout_draws"],prefix="di9")
        for arm in contract["online_arms"]:
            tag=f"{id}.{arm}"
            receipt=read(path/f"{tag}.resource.json")
            observed=one_run(path,tag,world,arm,receipt,contract,panel,e["worlds"][id][arm],c["journal_sha"][tag])
            rows[tag]=observed
            nulls.extend(observed["null_cases"])
            by_arm[arm].update(observed["resolutions"])
            totals.update(observed["costs"])
        identity[id]=rows[f"{id}.HARD-008"]["trace"]==rows[f"{id}.SOFT-PRED"]["trace"]
        check(set(r["worlds"][id]["streams"])=={"balanced_random","coverage_shared"}, f"replay streams {id}")
        for schedule,item in r["worlds"][id]["streams"].items():
            check(len(item["fixed_genealogy"])==2 and len(item["free_growth"])==8,f"replay roster {id} {schedule}")
            observations, used=generate_sealed_experience_stream(world,schedule,prefix="di9")
            check(len(observations)==item["n_obs"] and used==item["used_actions"]
                  and all(row[0] not in world.sealed_set for row in observations),f"replay experience {id} {schedule}")
    write_new(output,{"status":"READ_ONLY_AUDIT_PASSED","verified_runs":len(rows),"verified_source_files":len(m["sha256_lf"]),
                      "verified_checkpoint_scores":len(rows)*4,"verified_replay_input_streams":56,
                      "sealed_outcome_leaks":0,"verified_panel_cells_per_world":64,
                      "hard008_softpred_same_environment_trajectory":identity,"costs":dict(totals),"resolutions_by_arm":by_arm,
                      "iid_null_approved_cases":nulls,"raw_runs":rows})
    print(json.dumps({"runs":len(rows),"costs":dict(totals),"same_trajectories":sum(identity.values()),"nulls":nulls}))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
