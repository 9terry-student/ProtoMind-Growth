"""Independent scalar check of construction, policy learning and scope."""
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
from fkc018.verify import check_direct, check_sampling, coding, ids, json_bytes, packing, scalar_closure, scalar_grammar
from fkc019.verify import ScalarModel

from .source import PARAMS, PHASE, POLICIES, inherited


def parse_term(code):
    def atom(stream):
        symbol = next(stream)
        if symbol == "f":
            left,right = atom(stream),atom(stream)
            return left,right
        return int(symbol)

    stream = iter(code)
    tree = atom(stream)
    require(next(stream,None) is None,"Malformed recipe in native bank")
    return tree


def reference_action(matrix,base,upper,terms,budget,action):
    """Replay in scalar point IDs and independently derive every new witness."""
    witnessed = dict.fromkeys(base)
    frontier = list(product(witnessed,repeat=2))
    prior = {}
    ledger,called = [],[]
    derived = set()
    dependent_exploration = 0
    cursor = 0

    def status():
        if witnessed.keys() == upper:
            return "upper"
        if len(prior)==len(witnessed)**2:
            return "closure"
        return None

    def combine(a,b,stage,limit):
        nonlocal dependent_exploration
        if (a,b) in prior:
            return prior[(a,b)]
        if len(ledger)==limit:
            raise StopIteration
        out = matrix[a][b]
        require(out in upper,"A constructed tuple escapes the archived upper bound")
        prior[a,b] = out
        ledger.append([a,b,out,stage])
        if out not in witnessed:
            frontier.extend((v,out) for v in witnessed)
            frontier.extend((out,v) for v in witnessed)
            frontier.append((out,out))
            witnessed[out] = None
            if stage=="replay" or a in derived or b in derived:
                derived.add(out)
                dependent_exploration += stage!="replay"
        return out

    def explore(limit):
        nonlocal cursor
        while cursor<len(frontier) and len(ledger)<limit and witnessed.keys()!=upper:
            a,b = frontier[cursor]
            cursor += 1
            combine(a,b,"explore",limit)

    def replay(limit):
        def evaluate(node):
            if isinstance(node,int):
                return base[node % len(base)]
            a,b = node
            return combine(evaluate(a),evaluate(b),"replay",limit)

        for code,node in terms:
            if witnessed.keys()==upper:
                break
            start = len(witnessed)
            try:
                value = evaluate(node)
            except StopIteration:
                value = None
            called.append({"code":code,"output":value,"new_states":len(witnessed)-start})
            if value is None:
                break

    if action=="early":
        replay(budget//3)
    elif action in ("deferred","prefix"):
        explore(budget//3)
        if action=="deferred" and status() is None:
            replay(len(ledger)+budget//3)
    if action!="prefix":
        explore(budget)
    return {"mask":format(packing(witnessed),"x"),"certificate":status(),"work":len(ledger),
            "replay_work":sum(mark=="replay" for *_,mark in ledger),"dependent_states":dependent_exploration,
            "tried":called,"events":ledger}


def profile(engine,case,terms,budget,k):
    base = [coding(r,k) for r in case["basis"]]
    true = scalar_closure(base,engine.matrix)
    proof = engine.certify(packing(base))
    upper = ids(int(proof["mask"],16))
    prefix = reference_action(engine.matrix,base,upper,terms,budget,"prefix")
    known = ids(int(prefix["mask"],16))
    verified = {(a,b):out for a,b,out,_ in prefix["events"]}

    def available(term):
        if isinstance(term,int):
            return base[term%len(base)],0
        x,a = available(term[0])
        y,b = available(term[1])
        value = verified.get((x,y))
        return value,a+b+int(value is not None)

    marks = [available(term) for _,term in terms]
    features = [case["rank"],len(set(base)),len(known-set(base)),len(upper-known),
                sum(v is not None for v,_ in marks),sum(n for _,n in marks)]
    row = {"case":case,"upper":proof,"upper_gap":len(upper-set(base)),"features":features}
    require(true <= upper,"An abstract context bound is unsound")
    return row,base,true,upper,prefix["work"]


def paired_label(a,b):
    x = (a["certificate"] is not None,len(ids(int(a["mask"],16))))
    y = (b["certificate"] is not None,len(ids(int(b["mask"],16))))
    return (y>x)-(y<x)


def relation_summary(rows):
    return {"cases":len(rows),"exact":sum(r["certificate"] is not None for r in rows),
            "witnessed":sum(len(ids(int(r["mask"],16))) for r in rows),
            "work":sum(r["work"] for r in rows),"replay_work":sum(r["replay_work"] for r in rows),
            "dependent_states":sum(r["dependent_states"] for r in rows)}


def sampling(seeds,n):
    return {"seeds":seeds,"contexts_per_rank":n,"sample_attempt_cap":PARAMS["sample_attempt_cap"]}


def neighbors(memory,query):
    weights = PARAMS["distance_weights"]
    triples = [(sum(w*abs(a-b) for w,a,b in zip(weights,query,r["features"],strict=True)),i,r["label"])
               for i,r in enumerate(memory)]
    return sorted(triples)[:PARAMS["gate_neighbors"]]


def decision(labels):
    return sum(labels)>0


def choose_expected(policy,rows,memory):
    if policy=="first":
        return 0
    if policy=="upper_gap" or not memory:
        return min(range(len(rows)),key=lambda i:(-rows[i]["upper_gap"],i))
    scores = []
    for i,row in enumerate(rows):
        ranked = neighbors(memory,row["features"])
        good = sum(label>0 for _,_,label in ranked)
        scores.append((-min(good,len(ranked)-good),-ranked[0][0],-row["upper_gap"],i))
    return min(scores)[-1]


def verify_pilot(native,prior,origin,engine,terms,k):
    bounds = json.loads((PHASE/"results/opportunity.json").read_bytes())
    check_sampling(k,PARAMS["width"],native["pilot"],origin,
                   sampling(PARAMS["pilot_seeds"],PARAMS["pilot_count_per_rank"]),prior)
    for cost in PARAMS["probe_budgets"]:
        traces = {key:[] for key in ("fresh","deferred","early")}
        for case in native["pilot"]:
            _,b,_,u,_ = profile(engine,case,terms,cost,k)
            for act in traces:
                traces[act].append(reference_action(engine.matrix,b,u,terms,cost,act))
        evidence = [paired_label(a,b) for a,b in zip(traces["fresh"],traces["deferred"],strict=True)]
        exact = {a:relation_summary(q)["exact"] for a,q in traces.items()}
        actual = {**exact,"deferred_wins":evidence.count(1),"deferred_ties":evidence.count(0),
                  "deferred_losses":evidence.count(-1),
                  "perfect_fresh_deferred":sum(a["certificate"] is not None or b["certificate"] is not None
                                               for a,b in zip(traces["fresh"],traces["deferred"],strict=True))}
        require(actual==bounds[f"budget{cost}"],"Isolated pilot did not reproduce")


def check_acquisition(native,prior,origin,engine,terms,k):
    verify_pilot(native,prior,origin,engine,terms,k)
    check_sampling(k,PARAMS["width"],native["reserved"],origin,
                   sampling(PARAMS["probe_seeds"],PARAMS["probe_count_per_rank"]),prior+native["pilot"])
    b = PARAMS["train_budget"]
    total = PARAMS["cycles"]*PARAMS["episodes_per_cycle"]
    require(set(native["lines"])==set(map(str,PARAMS["lineage_seeds"])),"Lineage set changed")
    output,trained_types = {},{}
    for seed,line in native["lines"].items():
        batches = line["profiles"]
        require(len(batches)==total and all(len(group)==PARAMS["alternatives"] for group in batches),
                "Acquisition pool shape changed")
        for i,rows in enumerate(batches):
            require(all(r["case"]["rank"]==3+i%2 for r in rows),"Ranks were not alternated")
        s = int(seed)
        flat = [row["case"] for rank in (3,4) for group in batches for row in group if row["case"]["rank"]==rank]
        check_sampling(k,PARAMS["width"],flat,origin,sampling({"3":2*s,"4":2*s+1},len(flat)//2),
                       prior+native["pilot"]+native["reserved"])
        checked = [[profile(engine,r["case"],terms,b,k) for r in group] for group in batches]
        require([[row[0] for row in rs] for rs in checked]==batches,"Acquisition profile differed")
        common_work = sum(row[4] for rows in checked for row in rows)
        scalars = {}
        trained_types[seed] = {}
        for policy,records in line["acquisitions"].items():
            memory,categories = [],Counter()
            trajectory = {}
            repeats = set()
            for i,(group,known,record) in enumerate(zip(batches,checked,records,strict=True)):
                chosen = choose_expected(policy,group,memory)
                require(record["choice"]==chosen,"Endogenous experience selection differed")
                row,base,true,upper,paid = known[chosen]
                fresh = reference_action(engine.matrix,base,upper,terms,b,"fresh")
                replay = reference_action(engine.matrix,base,upper,terms,b,"deferred")
                label = paired_label(fresh,replay)
                entry = {"features":row["features"],"label":label}
                memory.append(entry)
                for what in (fresh,replay):
                    witness = ids(int(what["mask"],16))
                    require(witness <= true and (what["certificate"] is None or witness==true),
                            "Bad training witness or certificate")
                expense = fresh["work"]+replay["work"]-paid
                require({"choice":chosen,"fresh":fresh,"deferred":replay,"evidence":entry,
                         "shared_work":paid,"paid_work":expense}==record,"Acquisition label or paired proof changed")
                cur = trajectory.setdefault(str(i//PARAMS["episodes_per_cycle"]+1),Counter())
                categories[str(label)] += 1
                cur[str(label)] += 1
                cur["fresh_exact"] += fresh["certificate"] is not None
                cur["deferred_exact"] += replay["certificate"] is not None
                cur["replay_dependent_states"] += replay["dependent_states"]
                cur["true_reachable_gap"] += len(true-set(base))
                cur["theory_gap"] += row["upper_gap"]
                cur["incremental_action_work"] += expense-paid
                repeats.add(engine.orbit(packing(true)))
            trained_types[seed][policy] = repeats
            scalars[policy] = {"labels":categories,"trajectory":trajectory,"relation_types":len(repeats),
                               "memory_payload_bytes":json_bytes(memory),
                               "paid_pair_work_including_all_profiles":common_work+sum(
                                   m["incremental_action_work"] for m in trajectory.values())}
        pairs = line["acquisitions"]
        changed = sum(a["choice"]!=b["choice"] for a,b in zip(pairs["knowledge"],pairs["upper_gap"],strict=True))
        output[seed] = {"shared_profile_work":common_work,"policies":scalars,
                        "knowledge_choices_changed_vs_gap":changed}
    return output,trained_types


def comparison(on,off):
    gain,loss,more,fewer = 0,0,0,0
    for a,b in zip(on,off,strict=True):
        gain += a["certificate"] is not None and b["certificate"] is None
        loss += a["certificate"] is None and b["certificate"] is not None
        x,y = ids(int(a["mask"],16)),ids(int(b["mask"],16))
        more += len(x-y)
        fewer += len(y-x)
    return {"gained_exact":gain,"lost_exact":loss,"gained_states":more,"lost_states":fewer}


def check_probes(native,probe,controls,engine,terms,k,trained_types):
    cases = native["reserved"]
    exact = []
    for c,raw,paired in zip(cases,controls["original"]["raw"],controls["same_kernel"]["raw"],strict=True):
        seeds = [coding(row,k) for row in c["basis"]]
        truth = scalar_closure(seeds,engine.matrix)
        check_direct(raw,truth,seeds,engine.matrix,k)
        parity = reference_action(engine.matrix,seeds,ids(engine.full),[],len(engine.matrix)**2,"fresh")
        require(paired==parity and ids(int(paired["mask"],16))==truth,"Exact kernel control differed")
        exact.append(truth)
    scopes = {name: [i for i,c in enumerate(cases) if c["rank"]==int(name)] for name in ("3","4")}
    scopes["all"] = list(range(len(cases)))
    make_subset = lambda rows,positions: [rows[i] for i in positions]

    result = {}
    for budget,cohort in probe["response"].items():
        b = int(budget)
        checks = [profile(engine,c,terms,b,k) for c in cases]
        require(cohort["profiles"] == [row[0] for row in checks],"Reserved probe features changed")
        r = cohort["controls"]
        for name,rows in r.items():
            for record,(_,base,actual,upper,_) in zip(rows,checks,strict=True):
                native_action = reference_action(engine.matrix,base,upper,terms,b,name)
                require(native_action == record,"Fixed replay comparison changed")
                v = ids(int(record["mask"],16))
                require(v <= actual and (record["certificate"] is None or v==actual),
                        "A held-out constructive claim failed verification")
        labels = [paired_label(f,d) for f,d in zip(r["fresh"],r["deferred"],strict=True)]
        level = {
            "fixed":{scope:{a:relation_summary(make_subset(q,indices)) for a,q in r.items()}
                     for scope,indices in scopes.items()},
            "deferred_vs_fresh":comparison(r["deferred"],r["fresh"]),
            "deferred_vs_early":comparison(r["deferred"],r["early"]),
            "paired_labels":dict(Counter(map(str,labels))),
            "perfect_gate_exact":sum(f["certificate"] is not None or d["certificate"] is not None
                                     for f,d in zip(r["fresh"],r["deferred"],strict=True)),
            "loose_bounds":[{"probe":i,"positions":cases[i]["positions"],
                             "unreached":sorted(upper-actual)}
                            for i,(_,_,actual,upper,_) in enumerate(checks) if actual!=upper],
            "lineages":{}
        }
        for seed,streams in cohort["decisions"].items():
            all_arms = native["lines"][seed]["acquisitions"]
            line = {}
            for policy,cycles in streams.items():
                records = all_arms[policy]
                visits = {}
                unseen = [engine.orbit(packing(r)) not in trained_types[seed][policy] for r in exact]
                for cycle,gates in cycles.items():
                    memory = [e["evidence"] for e in records[:int(cycle)*PARAMS["episodes_per_cycle"]]]
                    visits[cycle] = {}
                    for gate,flags in gates.items():
                        if gate=="global":
                            selection = [decision([r["label"] for r in memory])]*len(cases)
                        else:
                            selection = [decision([t[2] for t in neighbors(memory,row["features"])])
                                         for row in cohort["profiles"]]
                        require(flags==selection,"Frozen knowledge gate decision changed")
                        obtained = [r["deferred" if use else "fresh"][i] for i,use in enumerate(selection)]
                        views = {scope:relation_summary(make_subset(obtained,idx)) for scope,idx in scopes.items()}
                        visits[cycle][gate] = {"outcomes":views,"replay_decisions":sum(selection),
                                               "declined_on_neutral":sum(not use and label==0 for use,label in zip(selection,labels,strict=True)),
                                               "declined_on_positive":sum(not use and label>0 for use,label in zip(selection,labels,strict=True)),
                                               "avoided_negative":sum(not use and label<0 for use,label in zip(selection,labels,strict=True)),
                                               "vs_deferred":comparison(obtained,r["deferred"]),
                                               "vs_fresh":comparison(obtained,r["fresh"]),
                                               "exact_new_to_acquisition":sum(n and x["certificate"] is not None
                                                                            for n,x in zip(unseen,obtained,strict=True))}
                line[policy] = visits
            level["lineages"][seed] = line
        result[budget] = level
    return result


def time_stats(values):
    return {"min":min(values),"median":median(values),"max":max(values)}


def timing(native,probes,controls,standalone):
    old = json.loads((PHASE.parent/"fkc020/results/summary.json").read_bytes())["timing"]
    values = {}
    for clock in ("cpu_ns","wall_ns"):
        learning = {n:t[clock] for n,t in native["timing"].items()}
        use = {n:t[clock] for n,t in probes["timing"].items()}
        charges = {}
        for seed,line in native["lines"].items():
            for policy in line["acquisitions"]:
                end = (learning["auth_and_theory_setup"]+learning["compile_recipe_profiles"]+
                       learning["probe_reservation"]+learning[f"{seed}_environments"]+
                       learning[f"{seed}_{policy}_learn"]+use["setup"]+use["compile"]+
                       use["24_profiles"]+use[f"24_{seed}_{policy}_{PARAMS['cycles']}_local"])
                charges[f"{seed}_{policy}"] = {"own_stages":end,
                     "with_source_reconstruction":end+old[clock]["source_reconstruction"]["median"]}
        visits = standalone["timings"]
        expected = {"upper_bound_construction"}
        for b in PARAMS["probe_budgets"]:
            expected.update(f"{b}_{kind}" for kind in ("fresh","early","deferred"))
            expected.update(f"{b}_{s}_{p}_{gate}" for s in native["lines"] for p in POLICIES
                            for gate in ("local","global"))
        require(len(visits)==PARAMS["timing_repetitions"] and all(set(x)==expected for x in visits),
                "Standalone measurements do not cover the registered actions")
        bare = {name:time_stats([r[name][clock] for r in visits]) for name in sorted(expected)}
        combined = {name:time_stats([r[name][clock]+r["upper_bound_construction"][clock] for r in visits])
                    for name in sorted(expected-{"upper_bound_construction"})}
        values[clock] = {"learning":learning,"deployment":use,
                         "standalone":bare,"standalone_plus_upper":combined,
                         "direct_original":time_stats([x["exact_closures"][clock] for x in controls["original"]["timing"]]),
                         "direct_same_kernel":time_stats([x["same_kernel"][clock] for x in controls["same_kernel"]["timing"]]),
                         "prior_recipe_reconstruction":old[clock]["source_reconstruction"]["median"],
                         "end_to_end":charges}
    return values


def report(native,probes,controls,standalone):
    cpu,elapsed = process_time_ns(),perf_counter_ns()
    origin,formulas,prior,recipes = inherited()
    require(native["recipes"]==recipes,"Native recipe bank changed")
    k,ops = make_prims(WORLD)
    require(len(ops)==1 and ops[0][1]==2,"Native algebra changed")
    primitive = [a for row in ops[0][2] for a in row]
    width = PARAMS["width"]
    grid = list(product(range(k),repeat=width))
    domains,syntax = scalar_grammar(k,width,grid)
    require(formulas==[{"literals":list(f),"mask":format(packing(xs),"x")}
                       for f,xs in zip(syntax,domains,strict=True)],"The inherited formula grammar changed")
    engine = ScalarModel(k,grid,primitive,domains)
    terms = [(code,parse_term(code)) for code in recipes]
    train,types = check_acquisition(native,prior,origin,engine,terms,k)
    held = check_probes(native,probes,controls,engine,terms,k,types)
    data = {"recipe_payload_bytes":json_bytes(recipes),"acquisition":train,"probes":held,
            "timing":timing(native,probes,controls,standalone)}
    data["assessment"] = {"cpu_ns":process_time_ns()-cpu,"wall_ns":perf_counter_ns()-elapsed}
    return data


def archives(path):
    names = ["learner.json","probes.json","controls.json","standalone.json"]
    with ZipFile(path) as data:
        require(sorted(data.namelist())==sorted(names) and data.testzip() is None,"Archive is malformed")
        return [json.loads(data.read(name)) for name in names]


def verify():
    store = PHASE/"results"
    for line in (store/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest,name = line.split()
        require(sha256((store/name).read_bytes()).hexdigest()==digest,f"Artifact checksum differs for {name}")
    reference = json.loads((store/"summary.json").read_bytes())
    reproduced = report(*archives(store/"run.zip"))
    reference.pop("assessment")
    reproduced.pop("assessment")
    require(reproduced==reference,"The independent scientific result changed")
    print("Verified contextual decisions, native training evidence, all primitive proofs, and both exact controls.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.archive is None:
        verify()
    else:
        dump(args.out,report(*archives(args.archive)))
