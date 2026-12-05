"""Independent verification with carrier truth and native exact relation evidence."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import combinations,product
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns,process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import dump
from fkc016.verify import require
from fkc018.verify import source_groups
from fkc022.verify import WORLD,exact_apply,independent_pack
from fkc023.source import source as old_actions
from fkc023.verify import verify_law

from .source import P,PHASE,extensional,generative


def shape(term,side):
    """Recover a term's directed interactions by postorder traversal."""
    if isinstance(term,int):
        return term,set()
    op,x,y = term
    require(op==0,"The verifier requires the registered primitive syntax")
    a,la = shape(x,side)
    b,lb = shape(y,side)
    h,g = (a,b) if side==0 else (b,a)
    return h,la|lb|{(h,g)}


def replay(t,point,k,primitive):
    if isinstance(t,int):
        return point[t]
    _,a,b = t
    return primitive[k*replay(a,point,k,primitive)+replay(b,point,k,primitive)]


def packed(t,seeds,k,primitive):
    if isinstance(t,int):
        return seeds[t]
    _,a,b = t
    return exact_apply(k,primitive,packed(a,seeds,k,primitive),packed(b,seeds,k,primitive))


def validate_relation(rows,data,width):
    unary = [sorted({x[i] for x in rows}) for i in range(width)]
    pairs = {(i,j):{(t[i],t[j]) for t in rows} for i,j in combinations(range(width),2)}
    require(data["domains"]==unary and data["relations"]==[
        [i,j,[list(x) for x in sorted(r)]] for (i,j),r in pairs.items()],"Learned native projections changed")

    def allowed(i,x,j,y):
        return (x,y) in pairs[i,j] if i<j else (y,x) in pairs[j,i]

    defaults = []
    for i in range(width):
        defaults.append(next((x for x in unary[i] if not any(not allowed(i,x,j,y)
                             for j in range(width) if i!=j for y in unary[j])),None))
    feasible = {q for q in product(*unary) if all((q[i],q[j]) in r for (i,j),r in pairs.items())}
    require(rows<=feasible,"Predicate projection lost a witnessed row")
    extra = min(feasible-rows) if feasible!=rows else None
    require(data["defaults"]==defaults and data["extra"]==(list(extra) if extra is not None else None),
            "Binary scope or safe-fill diagnosis changed")
    yes = extra is None and None not in defaults
    require(yes==data["certified_completion"],"Completion proof criterion changed")
    if yes:
        for pinned in product(*([None]+d for d in unary)):
            pins = [(i,x) for i,x in enumerate(pinned) if x is not None]
            feasible_locally = all(allowed(i,x,j,y) for (i,x),(j,y) in combinations(pins,2))
            possible = any(all(q[i]==x for i,x in pins) for q in rows)
            completion = tuple(defaults[i] if x is None else x for i,x in enumerate(pinned))
            require(possible==feasible_locally and (not possible or completion in rows),
                    "Certified fill fails on a native partial observation")
    return ("certified" if yes else "binary_without_default" if extra is None else "nonbinary")


def check_induction(native,k,primitive,old):
    law = verify_law(k,primitive,old_actions(),old)
    model = native["model"]
    require(model==native["reconstructed"],"Reconstruction changed the induced program")
    require(all(p["proof"]["reason"]!="certified" for p in native["projection_only"]),
            "The projection-only control can already verify the prerequisite")
    bounds = law["bounds"]
    active = [i for i,(lo,hi) in enumerate(bounds) if lo!=hi]
    require(model["side"]==law["side"] and model["active"]==active and {b[0] for b in bounds}=={model["bottom"]},
            "The induced observations do not agree with their generative source")
    side = model["side"]
    rows = set()
    for a,b in product(active,repeat=2):
        result = primitive[a*k+b] if side==0 else primitive[b*k+a]
        if result==bounds[a][-1]:
            rows.add((a,b))
    require(model["rows"]==[list(p) for p in sorted(rows)],"The conditioned live relation changed")
    require(validate_relation(rows,model["completion"],2)=="certified","Invalid edge completion certificate")
    grid = list(product(range(k),repeat=4))
    types = source_groups(extensional(),grid,k)
    representatives = {}
    for mask in types:
        relation = {grid[i] for i in range(len(grid)) if mask & (1<<i)}
        representatives[format(mask,"x")] = relation
    status = Counter()
    examples = {}
    for row in native["extensional"]:
        name = row["type"]
        native_rows = representatives.pop(name)
        require(row["rows"]==len(native_rows),"Wrong extensional experiment domain size")
        mode = validate_relation(native_rows,row["result"],4)
        status[mode] += 1
        examples.setdefault(mode,{"type":name,"evidence":row["result"]})
    require(not representatives,"Missed a native relation type")
    return {"counts":status,"examples":examples}


def check_pair(pair,k,rank,seeds,primitive,model,result,direct):
    side = model["side"]
    a,b = pair["left"],pair["right"]
    x,y = packed(a,seeds,k,primitive),packed(b,seeds,k,primitive)
    bottom = model["bottom"]
    support_1 = sum(mask for color,mask in enumerate(x) if color!=bottom)
    support_2 = sum(mask for color,mask in enumerate(y) if color!=bottom)
    first = support_1&~support_2==0
    second = support_2&~support_1==0
    equal = x==y
    reference = {"left_implies_right":first,"right_implies_left":second,"equal":equal,
                 "support_sizes":[support_1.bit_count(),support_2.bit_count()]}
    require(reference==direct and all(result[f]==reference[f] for f in
            ("left_implies_right","right_implies_left","equal")),"A symbolic verdict disagrees with primitive computation")
    h,left = shape(a,side)
    j,right = shape(b,side)
    require(result["heads"]==[h,j],"Wrong term head")
    if pair["kind"]=="edit":
        require(h==j and left^right=={tuple(pair["toggled"])},"Native challenge was not a legal one-edge edit")

    def both(pin):
        require(len(pin)==rank and all(0<=x<k for x in pin),"Invalid witness assignment")
        return replay(a,pin,k,primitive),replay(b,pin,k,primitive)

    for label,case,direction in (("left_counterexample",first,True),("right_counterexample",second,False)):
        point = result[label]
        require(case==(point is None),"Missing conditional counterexample")
        if point is not None:
            u,v = both(point)
            require((u!=bottom and v==bottom) if direction else (v!=bottom and u==bottom),
                    "Invalid support counterexample")
    any_diff = result["difference"]
    require(equal==(any_diff is None),"Invalid extensional comparison certificate")
    if any_diff is not None:
        u,v = both(any_diff)
        require(u!=v,"Constructed counterexample does not separate term values")
    category = "equal" if equal else "head_output" if first and second else "support"
    require(result["difference_kind"]==(category if not equal else None),"Wrong inequivalence diagnosis")
    return category


def check_heads(raw,heads,k,primitive,extensional_models):
    model = raw["model"]
    side = model["side"]
    result = {}
    for text_rank,line in heads["rerooted"].items():
        rank = int(text_rank)
        grid = list(product(range(k),repeat=rank))
        seeds = [independent_pack(row,k) for row in zip(*grid,strict=True)]
        expected = set()
        known = raw["scopes"][text_rank]["pairs"]
        for i,pair in enumerate(known):
            h,edges = shape(pair["left"],side)
            nodes = {h}|{x for e in edges for x in e}
            for j in nodes-{h}:
                closed = {j}
                while True:
                    reach = closed | {v for u,v in edges if u in closed}
                    if reach==closed:
                        break
                    closed = reach
                if reach==nodes:
                    expected.add((i,j))
        observed = set()
        totals = Counter()
        for row,direct in zip(line["structural"],line["direct"],strict=True):
            i,j = row["source"],row["head"]
            observed.add((i,j))
            a,b = known[i]["left"],row["term"]
            h,first = shape(a,side)
            j2,second = shape(b,side)
            require(h!=j and j2==j and first==second,"A rerooting changed its native interaction set")
            x = packed(a,seeds,k,primitive)
            y = packed(b,seeds,k,primitive)
            bottom = model["bottom"]
            require(x[bottom]==y[bottom] and direct=={"same_support":True,"equal":x==y},
                    "Rerooting did not conserve live support")
            pin = row["one_pin"]
            require((pin is None)==(x==y),"One-coordinate completion did not agree with primal semantics")
            if pin is not None:
                require(replay(a,pin,k,primitive)!=replay(b,pin,k,primitive),"Wrong one-pin witness")
            totals["same_support"] += 1
            totals["identical_output"] += x==y
            totals["different_output"] += x!=y
        require(observed==expected and len(observed)==len(line["direct"]),"A possible distinct root was skipped")
        result[text_rank] = totals
    ext_checks = 0
    guaranteed = {r["type"] for r in raw["extensional"] if r["result"]["certified_completion"]}
    require(set(heads["extensional"])==guaranteed,"An eligible native relation was omitted")
    for t,checks in heads["extensional"].items():
        rows = extensional_models[t]
        require([(i,j) for i,j,_ in checks]==list(combinations(range(4),2)),"Position comparisons incomplete")
        for i,j,witness in checks:
            equivalent = all(row[i]==row[j] for row in rows)
            require((witness is None)==equivalent,"One-pin test does not generalize to this extensional relation")
            if witness is not None:
                require(tuple(witness) in rows and witness[i]!=witness[j],"Wrong relation witness")
            ext_checks += 1
    return {"scope":result,"extensional_pairs":ext_checks}


def median_stage(row,stage):
    return {kind:median(x[stage][kind] for x in row["timings"]) for kind in ("cpu_ns","wall_ns")}


def report(native,controls,heads):
    cpu,wall = process_time_ns(),perf_counter_ns()
    k,primitives = make_prims(WORLD)
    require(len(primitives)==1 and primitives[0][1]==2,"Wrong original carrier")
    primitive = [v for line in primitives[0][2] for v in line]
    old = generative()
    induction = check_induction(native,k,primitive,old)
    aliases = sum(shape(row["term"],0)!=shape(q["full_original"]["term"],0)
                  for row,q in zip(old["scenarios"],old["queries"]["raw"],strict=True))
    pilot = json.loads((PHASE/"results/opportunity.json").read_bytes())
    require(aliases==pilot["distinct_rooted_graph_aliases"],"Archived alias opportunity conflicted")
    reports = {}
    for r,data in native["scopes"].items():
        rank = int(r)
        grid = list(product(range(k),repeat=rank))
        seeds = [independent_pack(col,k) for col in zip(*grid,strict=True)]
        conditions = {}
        for pair,result,direct in zip(data["pairs"],data["comparison"]["raw"],controls[r]["comparison"]["raw"],strict=True):
            diagnosis = check_pair(pair,k,rank,seeds,primitive,native["model"],result,direct)
            tally = conditions.setdefault(pair["kind"],Counter())
            tally[diagnosis] += 1
            tally["left_implies_right"] += result["left_implies_right"]
            tally["right_implies_left"] += result["right_implies_left"]
        require(all(sum(rows[k] for k in ("equal","support","head_output"))==P["pairs_per_kind"]
                    for rows in conditions.values()),"The registered pair allocation changed")
        reports[r] = {"cases":conditions,"valuation_count":len(grid),
                      "structural_timing":median_stage(data["comparison"],"theory_comparison"),
                      "direct_timing":median_stage(controls[r]["comparison"],"exact_table_comparison"),
                      "direct_setup":controls[r]["setup"]}
    rows = list(product(range(k),repeat=4))
    relation_types = {name:{rows[i] for i in range(len(rows)) if int(name,16)&(1<<i)}
                      for name in [q["type"] for q in native["extensional"]]}
    rerooting = check_heads(native,heads,k,primitive,relation_types)
    return {"rule":native["model"],"induction":induction,"comparison":reports,"rerooting":rerooting,
            "learning_timing":native["timing"],"reroot_timing":heads["timing"],
            "assessment":{"cpu_ns":process_time_ns()-cpu,"wall_ns":perf_counter_ns()-wall}}


def archives(path):
    names = ["native.json","controls.json","heads.json"]
    with ZipFile(path) as archive:
        require(sorted(archive.namelist())==sorted(names) and archive.testzip() is None,"Invalid archive")
        return [json.loads(archive.read(name)) for name in names]


def verify():
    folder = PHASE/"results"
    for row in (folder/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest,name = row.split()
        require(sha256((folder/name).read_bytes()).hexdigest()==digest,f"Checksum mismatch for {name}")
    expected = json.loads((folder/"summary.json").read_bytes())
    actual = report(*archives(folder/"run.zip"))
    expected.pop("assessment")
    actual.pop("assessment")
    require(json.loads(json.dumps(actual))==expected,"The independent readout changed")
    print("Verified source constraints, exact comparisons, primitive witnesses, and one-pin rerooting.")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    if args.archive is None:
        verify()
    else:
        dump(args.out,report(*archives(args.archive)))
