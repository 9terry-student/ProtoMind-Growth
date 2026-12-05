"""Independent term semantics, induction certificates, and frontier accounting."""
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
from fkc015.readout import scalar_closure
from fkc016.source import WORLD,inherited
from fkc016.verify import require

from .run import PHASE,SETTINGS


def point_eval(body,point,primitive,k):
    if isinstance(body,int):
        return point[body]
    require(len(body)==3 and body[0]==0,"Unexpected source primitive")
    return primitive[point_eval(body[1],point,primitive,k)*k+point_eval(body[2],point,primitive,k)]


def source_head(body,side):
    while not isinstance(body,int):
        _,a,b = body
        body = (a,b)[side]
    return body


def source_fibers(source,primitive,k,side):
    grid = list(product(range(k),repeat=source["arity"]))
    groups = [set() for _ in range(k)]
    for term in source["operators"]:
        head = source_head(term["body"],side)
        for point,witness in zip(grid,term["table"],strict=True):
            actual = point_eval(term["body"],point,primitive,k)
            require(witness == actual,"A native ternary proof is unsound")
            groups[point[head]].add(actual)
    return [sorted(s) for s in groups]


def base_fibers(primitive,k,side):
    def step(a,b):
        return primitive[a*k+b] if side==0 else primitive[b*k+a]

    centers = []
    for a in range(k):
        seen = [a]
        for u in seen:
            for b in range(k):
                reached = step(u,b)
                if reached not in seen:
                    seen.append(reached)
        centers.append(sorted(seen))
    return centers


def verify_schema(record,k,primitive,fibers):
    side = record["anchor_side"]
    require(record["fibers"]==fibers,"Anchored evidence disagreed")
    def step(a,b):
        return primitive[a*k+b] if side==0 else primitive[b*k+a]

    proof = record["proof"]
    reason = proof["reason"]
    if reason == "fiber_escape":
        a,u,b,v = proof["witness"]
        require(u in fibers[a] and step(u,b)==v and v not in fibers[a],"Invalid anchored-closure counterexample")
    elif reason == "conflicting_action":
        def interpret(witness):
            a,u,b = witness
            require(u in fibers[a],"Counterexample lacks a represented input")
            return [u,a if b is None else step(a,b)],u if b is None else step(u,b)
        lhs,x = interpret(proof["first"])
        rhs,y = interpret(proof["second"])
        require(lhs==rhs==proof["pair"] and [x,y]==proof["outputs"] and x!=y,
                "Invalid action collision counterexample")
    elif reason == "certified":
        merged = proof["merge"]
        observed = {}
        for a,fiber in enumerate(fibers):
            require(a in fiber,"Missing anchor projection")
            for u in fiber:
                observed[u,a] = u
                for b in range(k):
                    e,out = step(a,b),step(u,b)
                    require(e in fiber and out in fiber,"The anchored representation does not stay closed")
                    require(merged[u*k+e]==out,"The factor equation has a counterexample")
                    observed[u,e] = out
            for u,v,w in product(fiber,repeat=3):
                uv,vw = merged[u*k+v],merged[v*k+w]
                require(uv in fiber and vw in fiber,"The merge is undefined or escapes its fiber")
                require(merged[u*k+a]==merged[a*k+u]==merged[u*k+u]==u,"Neutral or idempotent law failed")
                require(uv==merged[v*k+u] and merged[uv*k+w]==merged[u*k+vw],
                        "The merge is not a commutative associative law")
        require(merged == [observed.get((u,v)) for u,v in product(range(k),repeat=2)],
                "The accepted table includes a value absent from the checked law")
        require(proof["facts"] == sum(map(len,fibers))*k and
                proof["law_triples"] == sum(len(d)**3 for d in fibers),"Incorrect induction scope accounting")
    else:
        raise ValueError(f"Unexpected schema outcome {reason}")


def derive_fields(source,k,raw):
    field = raw["field"]
    grid = list(product(range(k),repeat=6))
    projections = list(combinations(range(6),source["arity"]))
    reported = []
    for seed in SETTINGS["field_seeds"]:
        indices = sorted(Random(seed).sample(range(len(grid)),SETTINGS["field_width"]))
        by_projection = []
        for axes in projections:
            coded = []
            for j in indices:
                idx = 0
                for axis in axes:
                    idx = idx*k+grid[j][axis]
                coded.append(idx)
            by_projection.append(coded)
        signatures = {tuple(row["table"][i] for i in ids) for row in source["operators"] for ids in by_projection}
        reported.append({"seed":seed,"points":indices,"native_signatures":len(signatures)})
    require(field["pools"]==reported,"The native observation fields changed")
    selected = min(range(len(reported)),key=lambda i:(-reported[i]["native_signatures"],i))
    require(selected==field["chosen"],"Field-selection rule was misapplied")
    return {"full4":list(product(range(k),repeat=4)),"full5":list(product(range(k),repeat=5)),
            "generated6":[grid[i] for i in reported[selected]["points"]],"full6":grid}


def independent_pack(row,k):
    return tuple(sum(1<<i for i,r in enumerate(row) if r==a) for a in range(k))


def exact_apply(k,table,left,right):
    bits = [0]*k
    for i,l in enumerate(left):
        for j,r in enumerate(right):
            bits[table[i*k+j]] |= l&r
    return tuple(bits)


def digest(rows,width):
    return sha256(b"".join(x.to_bytes((width+7)//8,"little") for row in sorted(rows) for x in row)).hexdigest()


def check_essential(rows,k,rank):
    masks = [(stride,sum(1<<p for p in range(k**rank) if (p//stride)%k==0))
             for stride in (k**i for i in range(rank))]
    summary = Counter()
    for q in rows:
        depends = 0
        for stride,neutral in masks:
            if any((plane&neutral)!=((plane>>(v*stride))&neutral)
                   for plane in q[1:] for v in range(1,k)):
                depends += 1
        summary[depends] += 1
    return dict(sorted(summary.items()))


def check_complete(k,table,assign,record,side):
    """Check witness induction and saturation using the original primitive."""
    c = record["certificate"]
    roots = [independent_pack(col,k) for col in zip(*assign,strict=True)]
    terms,heads = [],[]
    groups = [set() for _ in roots]

    def act(left,right):
        return exact_apply(k,table,*( (left,right) if side==0 else (right,left) ))

    for n,proof in enumerate(c["proofs"]):
        if isinstance(proof,int):
            require(0<=proof<len(roots),"A projection witness is out of scope")
            row = roots[proof]
            head = proof
        else:
            a,b = proof
            require(0<=a<n and 0<=b<n,"The witness graph is not a finite derivation")
            row = exact_apply(k,table,terms[a],terms[b])
            head = heads[(a,b)[side]]
        require(row not in groups[head],"Unexpected duplicate anchored witness")
        groups[head].add(row)
        terms.append(row)
        heads.append(head)
    universe = set(terms)
    require(len(universe)==record["states"] and digest(universe,len(assign))==record["digest"],
            "Reconstructed term family differs")
    require([len(group) for group in groups]==record["fiber_sizes"],"Incorrect anchored family size")

    abstract_merges = 0
    for i,(seed,sequence) in enumerate(zip(roots,c["effects"],strict=True)):
        reached = {seed}
        for j in sequence:
            require(0<=j<len(terms),"Unknown effect witness")
            right = terms[j]
            require(act(seed,right) not in reached,"An installed effect was redundant")
            abstract_merges += len(reached)
            reached |= {act(x,right) for x in reached}
        require(reached==groups[i],"Independent action saturation gave another family")
        require(all(act(seed,z) in reached for z in universe),"An available primitive action was missed")
    real_effects = list(map(len,c["effects"]))
    total_effects = len(roots)*len(universe)
    require(real_effects==record["installed_effects"] and record["counts"]==
            {"primitive_effects":total_effects,"abstract_merges":abstract_merges,
             "redundant_effects":total_effects-sum(real_effects)},"Certified work accounting differed")
    return universe


def cpu_and_elapsed(native):
    out = {}
    for clock in ("cpu_ns","wall_ns"):
        primary = [s["close"][clock] for s in native["timing"]]
        complete = [sum(v[clock] for v in s.values()) for s in native["timing"]]
        out[clock] = {"construction_median":median(primary),"construction_min":min(primary),
                      "construction_max":max(primary),"construction_and_hash_median":median(complete)}
    return out


def assess(raw,frontier,extended):
    cpu,wall = process_time_ns(),perf_counter_ns()
    k,prims = make_prims(WORLD)
    require(len(prims)==1 and prims[0][1]==2,"Wrong foundational primitive")
    table = [v for row in prims[0][2] for v in row]
    source,_ = inherited()
    exact3,_ = scalar_closure(k,[(2,table)],3,256)
    require({tuple(r["table"]) for r in source["operators"]}==exact3,"Ternary source differs from primitive closure")
    require(raw["source_shapes"]=={"arity":3,"operators":len(exact3),"rebuilt_operators":len(exact3)},
            "Historical source accounting disagreed")
    for side in (0,1):
        native = source_fibers(source,table,k,side)
        direct = base_fibers(table,k,side)
        for tag,expected in (("native",native),("historical_reconstruction",native),
                             ("primitive",direct),("projection",[[a] for a in range(k)])):
            require(raw[tag][side]["anchor_side"]==side,"Wrong directional hypothesis")
            verify_schema(raw[tag][side],k,table,expected)
    fields = derive_fields(source,k,raw)
    directions = [row["anchor_side"] for row in raw["native"] if row["proof"]["reason"]=="certified"]
    require(len(directions)==1 and "abort" not in frontier,"The exact frontier did not have a unique verified direction")
    require(frontier["same_compiler"] and raw["primitive"]==raw["native"]==raw["historical_reconstruction"],
            "Primitive-only reconstruction differs from inherited compilation")
    scopes = {}
    certificate_cost = {}
    for name,assign in fields.items():
        workload = frontier[name]
        require(workload["width"]==len(assign) and workload["rank"]==len(assign[0]),"Frontier scope changed")
        native,control = (workload[a]["raw"] for a in ("factored","direct"))
        paid = native["counts"]["primitive_effects"]+native["counts"]["abstract_merges"]
        require(paid<=SETTINGS["evaluation_cap"] and control["work"]<=SETTINGS["evaluation_cap"],
                "A scope exceeded its shared work cap")
        if control["status"]=="work_cutoff":
            require(control["work"]==SETTINGS["evaluation_cap"],"Premature direct work cutoff")
        if native["status"]=="state_cutoff" or control["status"]=="state_cutoff":
            require(native["states"]==control["states"]==SETTINGS["state_cap"],"State cutoff accounting changed")
        result = {"width":len(assign), "rank":len(assign[0]),"factored":{k:v for k,v in native.items() if k!="certificate"},
                  "direct":control,"measurements":{a:cpu_and_elapsed(workload[a]) for a in ("factored","direct")},
                  "setup":workload["setup"]}
        if native["status"]=="complete":
            start_cpu,start_wall = process_time_ns(),perf_counter_ns()
            population = check_complete(k,table,assign,native,directions[0])
            certificate_cost[name] = {"cpu_ns":process_time_ns()-start_cpu,
                                      "wall_ns":perf_counter_ns()-start_wall}
            result["certificate_bytes"] = len(json.dumps(native["certificate"],separators=(",",":")).encode())
            if name=="full4":
                earlier,_ = scalar_closure(k,[(2,table)],4,1200)
                require(population=={independent_pack(row,k) for row in earlier} and
                        native["digest"]==control["digest"] and control["status"]=="complete",
                        "Independent direct calibration disagreed")
            if name in extended:
                extra = extended[name]
                require(extra["status"]=="complete" and extra["digest"]==native["digest"] and
                        extra["states"]==native["states"] and extra["work"]==native["states"]**2,
                        "Extended direct computation disagreed with the exact frontier")
                result["extended_direct"] = extra
            if len(assign)==k**len(assign[0]):
                result["essential_variable_histogram"] = check_essential(population,k,len(assign[0]))
        else:
            require("certificate" not in native and name not in extended,"A cutoff was assigned an exact certificate")
        scopes[name] = result
    return {"schema":{name:raw[name] for name in ("native","primitive","projection","historical_reconstruction")},
            "source_shapes":raw["source_shapes"],"field":raw["field"],"learning_timing":raw["timing"],
            "scopes":scopes,"assessment":{"cpu_ns":process_time_ns()-cpu,"wall_ns":perf_counter_ns()-wall,
                                          "certificate_cost":certificate_cost}}


def archives(path):
    names = ["learning.json","frontier.json","extended.json"]
    with ZipFile(path) as data:
        require(sorted(data.namelist())==sorted(names) and data.testzip() is None,"Archive is malformed")
        return [json.loads(data.read(name)) for name in names]


def verify():
    repo = PHASE/"results"
    for line in (repo/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected,name = line.split()
        require(sha256((repo/name).read_bytes()).hexdigest()==expected,f"Artifact differs for {name}")
    reference = json.loads((repo/"summary.json").read_bytes())
    measured = assess(*archives(repo/"run.zip"))
    reference.pop("assessment")
    measured.pop("assessment")
    require(reference==json.loads(json.dumps(measured)),"Independent certificate or scientific result differs")
    print("Verified source witnesses, factor proof, exact scopes, matched cutoffs, extended closure and checksums.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--archive",type=Path)
    ap.add_argument("--out",type=Path)
    args = ap.parse_args()
    if args.archive is None:
        verify()
    else:
        dump(args.out,assess(*archives(args.archive)))
