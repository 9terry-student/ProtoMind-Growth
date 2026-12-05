"""Independent exact carrier assessment of adaptive abstraction and completion."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns,process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc016.verify import require
from fkc022.verify import WORLD
from fkc023.verify import projected_closure
from fkc024.completion import learn as preceding_binary_test

from .source import P,Q,PHASE,native_fields


def match(row,pins):
    return all(row[i]==v for i,v in pins)


def scalar_refine(k,width,truth,condition,known):
    """Replay every distinct oracle query against independent primitive rows."""
    model_scope = [t for t in truth if match(t,condition)]
    guaranteed = tuple(condition)
    fixed = dict(condition)
    free = [i for i in range(width) if i not in fixed]
    tally = Counter()
    cache = {}

    def ask(observation,stage):
        key = frozenset(guaranteed+tuple(map(tuple,observation)))
        if key in cache:
            tally["cache_hits"] += 1
        else:
            cache[key] = any(match(t,key) for t in model_scope)
            tally[stage] += 1
            require(len(cache)<=P["oracle_cap_per_node"],"Independent oracle crossed the paid cap")
        return cache[key]

    def shrink(pattern,stage):
        wanted = set(pattern)
        for literal in sorted(wanted):
            candidate = wanted-{literal}
            if not ask(candidate,stage):
                wanted = candidate
        return tuple(sorted(wanted))

    unary = [[fixed[i]] if i in fixed else [v for v in range(k) if ask([(i,v)],"unary")]
             for i in range(width)]
    patterns = {}
    trace = []
    for clause in known:
        if any(v not in unary[i] for i,v in clause):
            continue
        body = tuple((i,v) for i,v in clause if i in free)
        if any(set(p)<=set(body) for p in patterns):
            continue
        concise = shrink(body,"inheritance_minimization")
        patterns[concise] = None
        trace.append({"origin":"restriction","supplied":clause,"learned":concise})
    for row in product(*unary):
        if any(match(row,c) for c in patterns):
            tally["rows_pruned"] += 1
            continue
        if ask(list(enumerate(row)),"membership"):
            tally["witnessed_rows"] += 1
        else:
            concise = shrink([(i,row[i]) for i in free],"refinement")
            patterns[concise] = None
            trace.append({"origin":"counterexample","row":row,"learned":concise})

    primal = set(model_scope)
    for clause in patterns:
        require(not any(match(t,clause) for t in primal),"Forbidden pattern removes a valid assignment")
        require(all(any(match(t,set(clause)-{lit}) for t in primal) for lit in clause),
                "A learned pattern was not deletion-minimal")
    recover = {v for v in product(*unary) if all(not match(v,p) for p in patterns)}
    require(recover==primal,"The abstraction is not an exact representation of the tested relation")

    # A value can fill this coordinate safely iff replacing it in EVERY true row stays inside the relation.
    fills = []
    for i,values in enumerate(unary):
        verified = [v for v in values if all(row[:i]+(v,)+row[i+1:] in primal for row in primal)]
        predicted = [v for v in values if not any((i,v) in pattern for pattern in patterns)]
        require(verified==predicted,"Learned completion criterion disagrees with exact replacement")
        fills.append(verified[0] if verified else None)
    return {"status":"exact","domains":unary,"patterns":list(patterns),"defaults":fills,
            "paid_calls":len(cache),"work":dict(tally),"trace":trace}


def check_ladder(truth,width,record):
    unary = [sorted({v[i] for v in truth}) for i in range(width)]
    candidates = set(product(*unary))
    expected = []
    for arity in range(1,width+1):
        fields = list(combinations(range(width),arity))
        for coords in fields:
            projections = {tuple(r[i] for i in coords) for r in truth}
            candidates = {p for p in candidates if tuple(p[i] for i in coords) in projections}
        expected.append({"arity":arity,"retained":len(candidates),"scopes":len(fields)})
        if candidates==truth:
            break
    require(expected==record,"Exact static projection ladder changed")


def audit_nodes(k,width,truth,tree):
    conditions = [((),0,())]
    output = Counter()
    for index,node in enumerate(tree):
        prefix,depth,supplied = conditions[index]
        require(node["condition"]==[list(p) for p in prefix] and node["depth"]==depth and
                node["supplied"]==json.loads(json.dumps(supplied)),"A worklist condition lost provenance")
        warm = scalar_refine(k,width,truth,prefix,supplied)
        require(json.loads(json.dumps(warm))==node["model"],"Acquired child proof or accounting changed")
        output["nodes"] += 1
        output[f"depth_{depth}"] += 1
        output["all_nodes_with_default"] += None not in warm["defaults"]
        output["max_clause_width"] = max(output["max_clause_width"],max(map(len,warm["patterns"]),default=0))
        if depth:
            cold = scalar_refine(k,width,truth,prefix,())
            require(json.loads(json.dumps(cold))==node["rebuild"] and cold["defaults"]==warm["defaults"],
                    "Cold reconstruction altered the conditioned evidence")
            output["retained_child_calls"] += warm["paid_calls"]
            output["cold_child_calls"] += cold["paid_calls"]
            output["child_defaults"] += None not in warm["defaults"]
            output["children_retention_fewer_calls"] += warm["paid_calls"]<cold["paid_calls"]
            output["children_retention_more_calls"] += warm["paid_calls"]>cold["paid_calls"]
            output["children_equal_calls"] += warm["paid_calls"]==cold["paid_calls"]
        else:
            output["root_calls"] = warm["paid_calls"]
            output["root_default"] = int(None not in warm["defaults"])
            output["root_patterns"] = len(warm["patterns"])
            output["root_arity"] = max(map(len,warm["patterns"]),default=0)

        blocked = {i for i,v in enumerate(warm["defaults"]) if v is None}
        eligible = [i for i in range(width) if i not in dict(prefix) and len(warm["domains"][i])>1]
        score = {i:sum(1 for p in warm["patterns"] if any(i==x for x,_ in p) and
                   any(j in blocked for j,_ in p)) for i in eligible}
        pivot = sorted(eligible,key=lambda i:(-score[i],i))[0] if blocked and eligible else None
        require(node["pivot"]==pivot,"Continuation did not follow learned failure evidence")
        branches = {}
        if pivot is not None and depth<Q["max_depth"]:
            choices = warm["domains"][pivot]
            if len(conditions)+len(choices)<=Q["nodes_per_source"]:
                for v in choices:
                    branches[str(v)] = len(conditions)
                    query = tuple(sorted(prefix+((pivot,v),)))
                    conditions.append((query,depth+1,warm["patterns"]))
        if blocked and not branches:
            output["blocked_leaves"] += 1
        require(node["children"]==branches,"Continuation worklist differs")
    require(len(tree)==len(conditions),"The native worklist ended before its registered frontier")
    return output


def use_case(tree,probe,walk,i=0):
    """Independently interpret the compiled conditional proof tree."""
    record = tree[i]
    context = dict(record["condition"])
    union = probe|context
    if any(p in probe and probe[p]!=v for p,v in context.items()):
        return {"status":"impossible","proof":"context_conflict"}
    model = record["model"]
    if any(v not in model["domains"][p] for p,v in union.items()):
        return {"status":"impossible","proof":"unary"}
    pinned = set(union.items())
    if any({tuple(literal) for literal in pattern}<=pinned for pattern in model["patterns"]):
        return {"status":"impossible","proof":"forbidden_pattern"}
    if None not in model["defaults"]:
        return {"status":"member","row":[union.get(p,v) for p,v in enumerate(model["defaults"])]}
    if not walk or not record["children"]:
        return {"status":"open"}
    branches = [use_case(tree,union,walk,child) for child in record["children"].values()]
    first = next((q for q in branches if q["status"]=="member"),None)
    if first is not None:
        return first
    if all(q["status"]=="impossible" for q in branches):
        return {"status":"impossible","proof":"conditional_exhaustion"}
    return {"status":"open"}


def audit_probes(index,tree,truth,record,control):
    seed = Random(Q["held_seed"]+index)
    domains = tree[0]["model"]["domains"]
    rank = len(domains)
    expected = []
    for _ in range(Q["held_queries_per_source"]):
        fields = sorted(seed.sample(range(rank),seed.randint(1,rank-1)))
        expected.append([[i,seed.choice(domains[i])] for i in fields])
    require(expected==record["pins"],"Frozen probes do not reproduce")
    found = Counter()
    for q,root,conditional,baseline in zip(expected,record["root"],record["tree"],control,strict=True):
        observed = dict(q)
        right = [v for v in sorted(truth) if match(v,q)]
        stored = {"status":"member","row":list(right[0])} if right else {"status":"impossible"}
        require(stored==baseline,"Direct probe lookup changed")
        require(use_case(tree,observed,False)==root and use_case(tree,observed,True)==conditional,
                "The compiled program did not follow its certified decisions")
        for label,out in (("root",root),("tree",conditional)):
            if out["status"]=="member":
                require(tuple(out["row"]) in right,"False constructive completion")
            if out["status"]=="impossible":
                require(not right,"False impossibility certificate")
            found[label+"_"+out["status"]] += 1
        found["gained_witnesses"] += root["status"]=="open" and conditional["status"]=="member"
        found["gained_refutations"] += root["status"]=="open" and conditional["status"]=="impossible"
        found["lost_decisions"] += root["status"]!="open" and conditional["status"]=="open"
    return found


def audit_pilot(primitive,k):
    expected = json.loads((PHASE/"results/opportunity.json").read_bytes())["generative"]
    scope = list(product(range(k),repeat=P["rank"]))
    for row in expected:
        ids = sorted(Random(row["seed"]).sample(range(len(scope)),P["observation_width"]))
        truth = projected_closure(primitive,k,[scope[i] for i in ids])
        model,extra = preceding_binary_test(truth,P["observation_width"])
        require({"seed":row["seed"],"rows":len(truth),"binary_exact":extra is None,
                 "binary_defaults":None not in model.defaults}==row,"Pilot shape changed")


def audit_timings(trials,keys):
    require(len(trials)==Q["timing_repetitions"],"Incomplete timing repetitions")
    for trial in trials:
        require(set(trial)==set(keys),"Unexpected timing stages")
        for stage in trial.values():
            require(set(stage)=={"cpu_ns","wall_ns"} and min(stage.values())>=0,
                    "Invalid timing record")


def sum_timings(stages):
    stages = tuple(stages)
    return {unit:sum(stage[unit] for stage in stages) for unit in ("cpu_ns","wall_ns")}


def assess(archive):
    cpu,wall = process_time_ns(),perf_counter_ns()
    with ZipFile(archive) as zipped:
        names = ("native","probes","controls","parity")
        require(sorted(zipped.namelist())==sorted(f"{name}.json" for name in names),
                "Registered archive is incomplete")
        native,probes,controls,parity = (json.loads(zipped.read(f"{name}.json")) for name in names)
    k,operations = make_prims(WORLD)
    require(len(operations)==1 and operations[0][1]==2,"Registered primitive changed")
    primitive = [value for row in operations[0][2] for value in row]
    audit_pilot(primitive,k)
    from fkc023.source import source as action_evidence
    from fkc023.verify import verify_law
    from fkc024.source import generative as graph_evidence
    verify_law(k,primitive,action_evidence(),graph_evidence())
    require(native["law_reconstructed"],"The native structural prerequisite did not reconstruct")

    fields = json.loads(json.dumps(native_fields(k)))
    require(fields==native["sources"],"Registered field sample changed")
    ids = {spec["id"] for spec in fields}
    require(ids==set(native["trees"])==set(probes["results"])==set(controls["results"]),
            "An enrolled field is missing")
    require({key for key in ids if len(native["trees"][key])>1}==set(parity["timings"]),
            "The reconstruction timing omitted a child scope")
    groups,details = {},{}
    group_ids = {}
    for i,spec in enumerate(fields):
        key = spec["id"]
        group = spec.get("stratum",spec["kind"])
        group_ids.setdefault(group,[]).append(key)
        width = len(spec["field"])
        truth = projected_closure(primitive,k,spec["field"])
        if spec["kind"]=="extensional":
            grid = list(product(range(k),repeat=width))
            require(truth=={row for j,row in enumerate(grid) if int(spec["mask"],16)&(1<<j)},
                    "Inherited observation mask disagrees with primitive closure")
        tree = native["trees"][key]
        control = controls["results"][key]
        require(sorted(truth)==[tuple(r) for r in control["rows"]] and
                control["primitive_work"]==len(truth)**2,"Primitive control or cost changed")
        check_ladder(truth,width,control["ladder"])
        stats = audit_nodes(k,width,truth,tree)
        stats.update(audit_probes(i,tree,truth,probes["results"][key],control["matches"]))
        audit_timings(control["lookup_timings"],("lookup",))
        if key in parity["timings"]:
            audit_timings(parity["timings"][key],("retained","cold"))
        stats.update({
            "sources":1,"rows":len(truth),"primitive_work":control["primitive_work"],
            "root_beyond_binary":int(stats["root_arity"]>2),
            "max_paid_calls_per_node":max(n["model"]["paid_calls"] for n in tree),
            "model_bytes":len(json.dumps(
                [{"condition":n["condition"],"children":n["children"],"model":{
                 m:n["model"][m] for m in ("domains","patterns","defaults")}} for n in tree],
                separators=(",",":"))),
            "direct_table_bytes":len(json.dumps(control["rows"],separators=(",",":"))),
        })
        details[key] = {"group":group,"uniform_min_width":control["ladder"][-1]["arity"],**stats}
        rollup = groups.setdefault(group,Counter())
        max_keys = {"root_arity","max_clause_width","max_paid_calls_per_node"}
        rollup.update({m:n for m,n in stats.items() if m not in max_keys})
        for m in max_keys:
            rollup[m] = max(rollup[m],stats[m])

    timings = {}
    for group, ds in {"all":sorted(ids),**group_ids}.items():
        pair = [key for key in ds if key in parity["timings"]]
        timings[group] = {
            "oracle_setup":sum_timings(native["timing"][k+"_adapter"] for k in ds),
            "worklist_with_child_controls":sum_timings(native["timing"][k+"_adaptive"] for k in ds),
            "direct_primitive":sum_timings(controls["timing"][k+"_primitive"] for k in ds),
            "uniform_ladder":sum_timings(controls["timing"][k+"_ladder"] for k in ds),
            "root_lookup":sum_timings(probes["timing"][k+"_root_only"] for k in ds),
            "conditional_lookup":sum_timings(probes["timing"][k+"_conditional"] for k in ds),
            "direct_lookup":{unit:sum(median(t["lookup"][unit] for t in
                                 controls["results"][k]["lookup_timings"]) for k in ds)
                             for unit in ("cpu_ns","wall_ns")},
            "child_acquisition":{arm:[sum_timings(parity["timings"][k][i][arm] for k in pair)
                                      for i in range(Q["timing_repetitions"])]
                                 for arm in ("retained","cold")},
        }
    return {"scope":WORLD,"source_count":len(fields),"groups":groups,"sources":details,
            "timing":timings,"native_prerequisites":{stage:native["timing"][stage] for stage in
             ("authenticate_prior_law","primitive_reconstruction","native_source_fields")},
            "timing_setup":parity["setup"],"assessment":{"cpu_ns":process_time_ns()-cpu,
                                                          "wall_ns":perf_counter_ns()-wall}}


def verify_hashes(folder):
    checked = set()
    for line in (folder/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected,name = line.split()
        require(name in {"opportunity.json","run.zip","summary.json"} and name not in checked,
                "Unexpected entry in SHA256SUMS")
        require(sha256((folder/name).read_bytes()).hexdigest()==expected,f"Changed artifact {name}")
        checked.add(name)
    require(len(checked)==3,"Incomplete SHA256SUMS")


def without_clocks(value):
    if isinstance(value,dict):
        return {k:without_clocks(v) for k,v in value.items()
                if k not in {"timing","timings","setup","lookup_timings"}}
    if isinstance(value,list):
        return [without_clocks(v) for v in value]
    return value


def verify_replay(archive,replay):
    with ZipFile(archive) as frozen, ZipFile(replay) as fresh:
        require(sorted(frozen.namelist())==sorted(fresh.namelist()),"Replay archive is incomplete")
        for name in frozen.namelist():
            require(without_clocks(json.loads(frozen.read(name)))==without_clocks(json.loads(fresh.read(name))),
                    f"Deterministic replay changed {name}")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=PHASE/"results/run.zip")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--replay",type=Path,help="Compare independent run archives, excluding clock readings")
    args = parser.parse_args()
    if args.archive.parent.resolve()==(PHASE/"results").resolve():
        verify_hashes(args.archive.parent)
    record = assess(args.archive)
    if args.replay:
        assess(args.replay)
        verify_replay(args.archive,args.replay)
    if args.out:
        dump(args.out,record)
    elif args.archive.parent.resolve()==(PHASE/"results").resolve():
        frozen = json.loads((args.archive.parent/"summary.json").read_bytes())
        record.pop("assessment")
        frozen.pop("assessment")
        require(json.loads(json.dumps(record))==frozen,"Independent summary disagrees with the archive")
    print(json.dumps(record["groups"],indent=2))
