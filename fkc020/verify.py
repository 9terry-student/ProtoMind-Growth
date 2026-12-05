"""Independent proof, schedule, transfer, and cost assessment for FKC-020."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns, process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc016.verify import require
from fkc018.source import WORLD
from fkc018.verify import (check_direct, check_sampling, coding, ids, json_bytes, packing,
                           scalar_closure, scalar_grammar)
from fkc019.verify import ScalarModel

from .source import ARMS, PARAMS, PHASE, ancestors


def source_codes(nodes):
    code = []
    for node in nodes[:PARAMS["recipe_prefix_nodes"]]:
        code.append(str(node) if isinstance(node,int) else "f"+code[node[0]]+code[node[1]])
    eligible = []
    for term in reversed(code):
        if within(term) and term not in eligible:
            eligible.append(term)
    return eligible[:PARAMS["capacity"]]


def within(term):
    return PARAMS["min_recipe_primitive_occurrences"] <= term.count("f") <= PARAMS["max_recipe_primitive_occurrences"]


def derivation(code, projected, multiply):
    """Postorder interpretation from a character stream rather than a cached AST."""
    stream = iter(code)

    def read():
        symbol = next(stream)
        if symbol == "f":
            left,right = read(),read()
            return multiply(left,right)
        return projected[int(symbol) % len(projected)]

    value = read()
    require(next(stream,None) is None, "Malformed recipe suffix")
    return value


def check_episode(native, matrix, projected, upper, library, budget, exact):
    """Check the trace against the primitive and reconstruct its learning data."""
    queue = list(product(dict.fromkeys(projected),repeat=2))
    witnesses = {row: str(projected.index(row)) for row in projected}
    cached = {}
    events = native["events"]
    replay_nodes = set()
    dependent = set()
    discovered = []
    consumed = 0

    def product_at(left,right,stage):
        nonlocal consumed
        if (left,right) in cached:
            return cached[left,right]
        require(left in witnesses and right in witnesses and consumed < len(events),
                "Unwitnessed operand or missing primitive computation")
        value = matrix[left][right]
        require(events[consumed] == [left,right,value,stage], "Primitive result or order differed")
        consumed += 1
        cached[left,right] = value
        if value not in witnesses:
            code = "f"+witnesses[left]+witnesses[right]
            if len(code)>2*PARAMS["max_recipe_primitive_occurrences"]+1:
                code = "x"*(2*PARAMS["max_recipe_primitive_occurrences"]+2)
            queue.extend((x,value) for x in witnesses)
            queue.extend((value,x) for x in witnesses)
            queue.append((value,value))
            witnesses[value] = code
            if stage == "replay":
                replay_nodes.add(value)
            else:
                if left in replay_nodes or right in replay_nodes or left in dependent or right in dependent:
                    dependent.add(value)
                if within(code) and set(code)<=set("f0123"):
                    discovered.append(code)
        return value

    tried = []
    for term in library:
        if witnesses.keys() == upper:
            break
        before = len(witnesses)

        def paid(x,y):
            if consumed == budget//3 and (x,y) not in cached:
                raise StopIteration
            return product_at(x,y,"replay")

        try:
            result = derivation(term,projected,paid)
        except StopIteration:
            result = None
        tried.append({"code":term,"output":result,"new_states":len(witnesses)-before})
        if result is None:
            break
    replay_work = consumed

    for left,right in queue:
        if consumed == budget or witnesses.keys() == upper:
            break
        product_at(left,right,"explore")
    known = witnesses.keys()
    verdict = ("upper" if known == upper else
               "closure" if len(cached) == len(known)**2 else None)
    require(consumed == len(events) == native["work"] and native["replay_products"] == replay_work,
            "Primitive accounting or replay cap differed")
    require(native["tried_recipes"] == tried and native["exploration_recipes"] == discovered and
            native["dependent_exploration_states"] == len(dependent), "Recipe ancestry or admission evidence differed")
    require(packing(known) == int(native["witnesses"],16) and native["certificate"] == verdict,
            "Witness mask or local certificate differed")
    require(known <= exact and exact <= upper and (verdict is None or known == exact),
            "A constructive or theoretical bound is unsound")
    return dependent


def settings(seeds,count):
    return {"seeds":{str(r):s for r,s in seeds.items()}, "contexts_per_rank":count,
            "sample_attempt_cap":PARAMS["sample_attempt_cap"]}


def check_pilot(pilot, matrix, k):
    registered = json.loads((PHASE/"results/opportunity.json").read_bytes())
    counts, true_sizes = {}, []
    budgets = {int(b) for b in registered["budgets"]}
    for case in pilot:
        seeds = [coding(r,k) for r in case["basis"]]
        known = dict.fromkeys(seeds)
        queue = list(product(known,repeat=2))
        marks = []
        for a,b in queue:
            v = matrix[a][b]
            if v not in known:
                queue.extend((x,v) for x in known)
                queue.extend((v,x) for x in known)
                queue.append((v,v))
                known[v] = None
            marks.append(len(known))
        true_sizes.append(len(known))
        for b in budgets:
            n = marks[min(b,len(marks))-1]
            counts.setdefault(str(b),[]).append(len(known)-n)
    require(registered["cases"] == len(pilot) and registered["reachable_states"] == sum(true_sizes) and
            registered["range"] == [min(true_sizes),max(true_sizes)], "Pilot opportunity scope changed")
    require(registered["budgets"] == {b:{"exact_positives":sum(m==0 for m in rows),"missing":sum(rows)}
                                       for b,rows in counts.items()}, "Pilot budget counts changed")


def true_scope(engine, case, k):
    seed = [coding(row,k) for row in case["basis"]]
    exact = scalar_closure(seed,engine.matrix)
    return seed,exact


def check_training(raw, engine, origin, previous, k):
    check_sampling(k,PARAMS["width"],raw["pilot"],origin,settings({4:200010},32),previous)
    check_pilot(raw["pilot"],engine.matrix,k)
    probe_specs = settings({int(r):s for r,s in PARAMS["probe_seeds"].items()},PARAMS["probe_per_rank"])
    check_sampling(k,PARAMS["width"],raw["reserved"],origin,probe_specs,previous+raw["pilot"])
    require(raw["inherited"] == source_codes(origin["proofs"]), "Inherited witness syntax changed")
    require(set(raw["lines"]) == set(map(str,PARAMS["seeds"])), "Unexpected training seed")
    report, study_types = {}, {}
    episodes = PARAMS["blocks"]*PARAMS["episodes_per_block"]
    exposure = PARAMS["contexts_per_episode"]
    for seed,line in raw["lines"].items():
        schedule = line["schedule"]
        cases = [case for group in schedule for case in group["alternatives"]]
        check_sampling(k,PARAMS["width"],cases,origin,settings({4:int(seed)},episodes*exposure),
                       previous+raw["pilot"]+raw["reserved"])
        opportunities = Counter()
        selected = []
        for group in schedule:
            batch = []
            for case in group["alternatives"]:
                bases,actual = true_scope(engine,case,k)
                upper = engine.certify(packing(bases))
                batch.append((bases,actual,upper))
            require(len(batch) == exposure and [row[2] for row in batch] == group["upper"],
                    "Generated abstract experience is wrong")
            gaps = [len(ids(int(p["mask"],16))-set(b)) for b,_,p in batch]
            index = max(range(len(batch)), key=gaps.__getitem__)
            require(group["choice"] == index, "Experience selection changed")
            chosen = batch[index]
            selected.append(chosen)
            opportunities["chosen_reachable_gap"] += len(chosen[1])-len(set(chosen[0]))
            opportunities["first_reachable_gap"] += len(batch[0][1])-len(set(batch[0][0]))
            opportunities["chosen_strictly_more_opportunity"] += len(chosen[1])-len(set(chosen[0])) > len(batch[0][1])-len(set(batch[0][0]))
            opportunities["chosen_upper_exact"] += set(chosen[1]) == ids(int(chosen[2]["mask"],16))
        study_types[seed] = {engine.orbit(packing(actual)) for _,actual,_ in selected}
        arm_report = {}
        require(set(line["arms"]) == set(ARMS), "The experimental arms changed")
        for arm,rows in line["arms"].items():
            bank = list(raw["inherited"]) if arm.startswith("inherited") else []
            snapshots = [bank.copy()]
            history = {}
            offered = set()
            for i,((basis,exact,upper),visit) in enumerate(zip(selected,rows["visits"],strict=True)):
                check_episode(visit,engine.matrix,basis,ids(int(upper["mask"],16)),bank,
                              PARAMS["training_budget"],exact)
                index = i//PARAMS["episodes_per_block"]+1
                c = history.setdefault(str(index),Counter())
                c["exact_certificates"] += visit["certificate"] is not None
                c["witnessed_states"] += len(ids(int(visit["witnesses"],16)))
                c["primitive_work"] += visit["work"]
                c["replay_products"] += visit["replay_products"]
                c["replay_dependent_exploration"] += visit["dependent_exploration_states"]
                discovered = visit["exploration_recipes"]
                offered.update(discovered)
                if arm.endswith("retain"):
                    updated = []
                    for code in list(reversed(discovered))+bank:
                        if code not in updated:
                            updated.append(code)
                        if len(updated) == PARAMS["capacity"]:
                            break
                    bank = updated
                if (i+1) % PARAMS["episodes_per_block"] == 0:
                    snapshots.append(bank.copy())
            require(snapshots == rows["snapshots"], "A retained snapshot did not replay")
            arm_report[arm] = {"blocks":history, "unique_constructed_recipes":len(offered),
                               "final_bank_size": len(bank), "final_bank_bytes":json_bytes(bank),
                               "final_bank_new_to_ancestor":len(set(bank)-set(raw["inherited"]))}
        report[seed] = {"scope":{"types":len(study_types[seed]),**opportunities},"arms":arm_report}
    return report,study_types


def prefix_rows(rows, events, length):
    return set(rows) | {event[2] for event in events[:length]}


def case_metrics(records,bases,truth,upper,reference,novel,derived):
    out = Counter()
    for result,base,actual,bound,control,new,dependency in zip(records,bases,truth,upper,reference,novel,derived,strict=True):
        witnesses = ids(int(result["witnesses"],16))
        plain = ids(int(control["witnesses"],16))
        paid = result["replay_products"]
        replay = prefix_rows(base,result["events"],paid)
        initial = prefix_rows(base,control["events"],paid)
        out["cases"] += 1
        out["novel_cases"] += new
        out["exact"] += result["certificate"] is not None
        out["exact_novel"] += new and result["certificate"] is not None
        out["upper_certificates"] += result["certificate"] == "upper"
        out["closure_certificates"] += result["certificate"] == "closure"
        out["witnessed_states"] += len(witnesses)
        out["missing_true_states"] += len(actual-witnesses)
        out["unresolved_bound"] += len(bound-witnesses)
        out["primitive_work"] += result["work"]
        out["replay_products"] += paid
        out["early_gained_vs_reset"] += len(replay-initial)
        out["early_lost_vs_reset"] += len(initial-replay)
        out["final_gained_vs_reset"] += len(witnesses-plain)
        out["final_lost_vs_reset"] += len(plain-witnesses)
        out["exploration_gains_with_replay_ancestry"] += len(dependency-plain)
    return out


def paired(on,off):
    both = list(zip(on,off,strict=True))
    return {"gained_exact":sum(a["certificate"] is not None and b["certificate"] is None for a,b in both),
            "lost_exact":sum(a["certificate"] is None and b["certificate"] is not None for a,b in both),
            "gained_positive_states":sum(len(ids(int(a["witnesses"],16))-ids(int(b["witnesses"],16))) for a,b in both),
            "lost_positive_states":sum(len(ids(int(b["witnesses"],16))-ids(int(a["witnesses"],16))) for a,b in both)}


def transfer_example(raw,probes,projected,truth,k):
    """Identify a held-out completion with a new witness downstream of a retained recipe."""
    grid = list(product(range(k),repeat=PARAMS["width"]))
    key = f"{PARAMS['training_budget']}_{PARAMS['blocks']}"
    for seed,line in probes["results"].items():
        visits = raw["lines"][seed]["arms"]["empty_retain"]["visits"]
        for i,(on,off) in enumerate(zip(line["empty_retain"][key],line["empty_reset"][key],strict=True)):
            if on["certificate"] is None or off["certificate"] is not None:
                continue
            replayed = {r["output"]:r["code"] for r in on["tried_recipes"]
                        if r["output"] is not None and r["new_states"]}
            extra = ids(int(on["witnesses"],16))-ids(int(off["witnesses"],16))
            previous = set(projected[i])
            replay_new = set()
            for a,b,out,stage in on["events"]:
                if stage == "replay" and out not in previous:
                    replay_new.add(out)
                parents = (a,b)
                reused = [p for p in parents if p in replayed and p in replay_new]
                if out not in previous and stage == "explore" and out in extra and reused:
                    parent = reused[0]
                    recipe = replayed[parent]
                    first_seen = next(j+1 for j,row in enumerate(visits) if recipe in row["exploration_recipes"])
                    return {"lineage":seed,"probe":i,"positions":raw["reserved"][i]["positions"],
                            "source_episode": first_seen,"recipe":recipe,
                            "recipe_output": list(grid[parent]),"new_product": [list(grid[x]) for x in (a,b,out)],
                            "exact_size":len(truth[i]),"reset_size":len(ids(int(off["witnesses"],16))),
                            "retaining_work":on["work"],"reset_work":off["work"]}
                previous.add(out)
    return None


def check_probes(raw, probes, controls, parity, engine, types, k):
    direct = controls["direct"]["raw"]
    exact_total = 0
    true,projected,bounds,loose = [],[],[],[]
    grid = list(product(range(k),repeat=PARAMS["width"]))
    for case,pred,control,local in zip(raw["reserved"],probes["upper"],direct,parity["raw"],strict=True):
        base,actual = true_scope(engine,case,k)
        check_direct(control,actual,base,engine.matrix,k)
        upper = engine.certify(packing(base))
        require(pred == upper, "Demand-driven probe upper bound changed")
        bound = ids(int(pred["mask"],16))
        exact_total += bound == actual
        if bound != actual:
            loose.append({"probe":len(true),"rank":case["rank"],"positions":case["positions"],
                          "unreachable_allowed":[list(grid[i]) for i in sorted(bound-actual)]})
        check_episode(local,engine.matrix,base,ids(engine.full),[],len(engine.matrix)**2,actual)
        require(local["certificate"] is not None, "Matched-kernel control was incomplete")
        projected.append(base)
        true.append(actual)
        bounds.append(bound)
    require(set(raw["lines"]) == set(probes["results"]), "Missing lineage probes")
    rank_by_case = [c["rank"] for c in raw["reserved"]]
    orbit = [engine.orbit(packing(actual)) for actual in true]
    report = {}
    for seed,line in probes["results"].items():
        novelty = [o not in types[seed] for o in orbit]
        scopes = {"all":list(range(len(true)))}
        scopes.update({str(rank):[i for i,r in enumerate(rank_by_case) if r == rank] for rank in (3,4)})
        treatments, effects = {}, {}
        for arm,trial in line.items():
            expected = {f"{b}_{c}" for b in PARAMS["probe_budgets"] for c in
                        (range(PARAMS["blocks"]+1) if b==PARAMS["training_budget"] else (0,PARAMS["blocks"]))}
            require(set(trial) == expected, "Checkpoint budget or count changed")
            results = {}
            for check,records in trial.items():
                budget, cycle = map(int,check.split("_"))
                memory = raw["lines"][seed]["arms"][arm]["snapshots"][cycle]
                dependencies = [check_episode(x,engine.matrix,b,u,memory,budget,t)
                                for x,b,u,t in zip(records,projected,bounds,true,strict=True)]
                reset = line["empty_reset"][check]
                arrays = (records,projected,true,bounds,reset,novelty,dependencies)
                results[check] = {label:case_metrics(*([source[i] for i in indices] for source in arrays))
                                  for label,indices in scopes.items()}
            treatments[arm] = results
        for name,a,b in (("empty_retain_vs_reset","empty_retain","empty_reset"),
                         ("inherited_retain_vs_frozen","inherited_retain","inherited_frozen"),
                         ("inherited_frozen_vs_reset","inherited_frozen","empty_reset"),
                         ("inherited_retain_vs_reset","inherited_retain","empty_reset")):
            effects[name] = {check:paired(line[a][check],line[b][check]) for check in line[a]}
        report[seed] = {"arms":treatments,"paired":effects}
    return {"cases":len(true),"demand_upper_exact":exact_total,"true_states":sum(map(len,true)),
            "same_kernel_exact":len(true),"same_kernel_products":sum(r["work"] for r in parity["raw"]),
            "upper_bound_counterexamples":loose,
            "constructive_transfer_example":transfer_example(raw,probes,projected,true,k),
            "in_context_novel_state_scope":"Relation orbit absent from that lineage's selected training bases",
            "lineages":report}


def distribution(values):
    return {"min":min(values),"median":median(values),"max":max(values)}


def timing(raw,probes,controls,parity):
    result = {}
    for clock in ("cpu_ns","wall_ns"):
        native = {stage:time[clock] for stage,time in raw["timing"].items()}
        probing = {stage:time[clock] for stage,time in probes["timing"].items()}
        cold = [sum(stages[s][clock] for s in ("ternary","gluing","context","projected_proofs"))
                for stages in controls["cold"]["timing"]]
        direct = [row["exact_closures"][clock] for row in controls["direct"]["timing"]]
        same = [row["exact_same_kernel"][clock] for row in parity["timing"]]
        end = {}
        for seed in raw["lines"]:
            for arm in ARMS:
                spent = (native["setup_and_authentication"] + native["reserve_probes"] +
                         native["initial_recipe_extraction"] + native[f"{seed}_select_experiences"] +
                         native[f"{seed}_{arm}_train"] + probing["setup"] + probing["upper"] +
                         probing[f"{seed}_{arm}_{PARAMS['training_budget']}_{PARAMS['blocks']}"])
                inherited = median(cold) if arm.startswith("inherited") else 0
                end[f"{seed}_{arm}"] = {"paid":spent,"with_prior_reconstruction":spent+inherited}
        result[clock] = {"training_stages":native,"probe_stages":probing,
                         "direct_closure":distribution(direct),"same_kernel_closure":distribution(same),
                         "source_reconstruction":distribution(cold),
                         "same_kernel_experimental_setup":parity["setup"]["setup"][clock],
                         "end_to_end":end}
    result["five_cpu_second_window"] = {
        arm: data["with_prior_reconstruction"] <= PARAMS["cpu_window_ns"]
        for arm,data in result["cpu_ns"]["end_to_end"].items()}
    return result


def report(raw,probes,controls,parity):
    cpu, wall = process_time_ns(), perf_counter_ns()
    origin,formulas,prior = ancestors()
    k,ops = make_prims(WORLD)
    require(len(ops)==1 and ops[0][1]==2,"Wrong algebra for registered experiment")
    primitive = [x for row in ops[0][2] for x in row]
    grid = list(product(range(k),repeat=PARAMS["width"]))
    domains,syntax = scalar_grammar(k,len(grid[0]),grid)
    require(formulas == [{"literals":list(f),"mask":format(packing(m),"x")}
                         for f,m in zip(syntax,domains,strict=True)],"The native formula grammar changed")
    engine = ScalarModel(k,grid,primitive,domains)
    require(source_codes(controls["cold"]["raw"]["proofs"]) == raw["inherited"],
            "The full acquisition control rebuilt different initial knowledge")
    fitted,types = check_training(raw,engine,origin,prior,k)
    tests = check_probes(raw,probes,controls,parity,engine,types,k)
    overview = {"source":{"initial_recipes":len(raw["inherited"]),
                           "initial_recipe_payload_bytes":json_bytes(raw["inherited"])},
                "training":fitted,"probes":tests,"timing":timing(raw,probes,controls,parity)}
    overview["assessment"] = {"cpu_ns":process_time_ns()-cpu,"wall_ns":perf_counter_ns()-wall}
    return overview


def archives(path):
    names = ["learner.json","probes.json","controls.json","parity.json"]
    with ZipFile(path) as data:
        require(sorted(data.namelist()) == sorted(names) and data.testzip() is None,"Malformed FKC-020 archive")
        return [json.loads(data.read(n)) for n in names]


def verify():
    path = PHASE/"results"
    for row in (path/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest,name = row.split()
        require(sha256((path/name).read_bytes()).hexdigest()==digest,f"Checksum mismatch for {name}")
    replay = report(*archives(path/"run.zip"))
    previous = json.loads((path/"summary.json").read_bytes())
    replay.pop("assessment")
    previous.pop("assessment")
    require(replay==previous,"Independent belief and accounting replay differed")
    print("Verified all contexts, primitive traces, recipe banks, checkpoint results, exact controls and checksums.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path)
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    if args.archive is None:
        verify()
    else:
        dump(args.out,report(*archives(args.archive)))
