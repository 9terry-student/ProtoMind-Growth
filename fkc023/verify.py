"""Independent arithmetic and graph checks for FKC-023."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
from itertools import combinations,product
import json
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter_ns,process_time_ns
from zipfile import ZipFile

from fkc001.core.instances import make_prims
from fkc004.lineage import ROOT,dump
from fkc016.verify import require
from fkc022.verify import WORLD,check_complete,derive_fields,exact_apply,independent_pack,source_head,verify_schema
from fkc016.source import inherited
from fkc023.source import E1,P,PHASE,source


def word(term,seeds,k,math):
    if isinstance(term,int):
        require(0 <= term < len(seeds),"Invalid projection reference")
        return seeds[term]
    require(len(term)==3 and term[0]==0,"Unknown primitive")
    return exact_apply(k,math,word(term[1],seeds,k,math),word(term[2],seeds,k,math))


def value(row,index):
    return next(i for i,bits in enumerate(row) if (bits>>index)&1)


def verify_law(k,math,previous,native):
    for direction in (0,1):
        established = previous["native"][direction]
        fibers = established["fibers"]
        verify_schema(established,k,math,fibers)
        require(previous["primitive"][direction]==established,"Cold action foundation differed")
        verify_schema(previous["projection"][direction],k,math,[[a] for a in range(k)])
        inherited_law = native["prior"][direction]
        require(inherited_law==native["primitive"][direction],"Cold structural discovery differed")
        require(native["projection"][direction]["status"]=="no_verified_anchor","Projection-only check changed")
        if established["proof"]["reason"]!="certified":
            require(inherited_law["status"]=="no_verified_anchor","Subsequent law lacks its prerequisite")
            continue
        require(inherited_law["status"]=="certified_conjunction" and inherited_law["side"]==direction,
                "Missing second structural law")
        bounds = inherited_law["bounds"]
        merge = established["proof"]["merge"]
        for base,support in enumerate(fibers):
            low,high = bounds[base]
            require(high==base and set((low,high))==set(support) and
                    all(merge[low*k+u]==low for u in support),"The quotient is not the claimed ordered fiber")

        def step(a,b):
            return math[a*k+b] if direction==0 else math[b*k+a]

        def bit(a,u):
            lo,hi = bounds[a]
            require(u in (lo,hi),"A carrier result escapes the quotient")
            return int(u!=lo)

        rows = []
        for a,b in product(range(k),repeat=2):
            for x,y in product(fibers[a],fibers[b]):
                features = [bit(a,x),bit(b,y),bit(a,step(a,b))]
                seen = bit(a,step(x,y))
                require(int(all(features))==seen,"A feasible carrier case refutes conjunction")
                rows.append({"carrier":[a,b,x,y],"bits":features,"result":seen})
        require(inherited_law["observations"]==rows,"Native observation trace changed")
        boolean = {}
        rejects = {}
        for n in range(4):
            for order in combinations(range(3),n):
                values = {}
                for i,row in enumerate(rows):
                    key = tuple(row["bits"][j] for j in order)
                    if key in values and values[key][0]!=row["result"]:
                        rejects[order] = [values[key][1],i]
                        break
                    values.setdefault(key,(row["result"],i))
                else:
                    boolean[order] = [[list(q),v[0]] for q,v in sorted(values.items())]
        require(set(boolean)=={(0,1,2)},"Claim of three necessary features did not hold")
        require({tuple(x["features"]):x["rows"] for x in inherited_law["failed_subsets"]}==rejects and
                inherited_law["minimal_candidates"]==[{"features":[0,1,2],"table":boolean[(0,1,2)]}],
                "Feature induction or counterexamples differed")
    return next(p for p in native["prior"] if p["status"]=="certified_conjunction")


class IndependentGraph:
    """Set-valued characterization, independent of the learner's packed traversal."""
    def __init__(self,k,math,field,law):
        self.rank = len(field[0])
        self.columns = list(zip(*field,strict=True))
        self.bounds = law["bounds"]
        self.side = law["side"]
        self.support = [{p for p,a in enumerate(col) if self.bounds[a][0]!=self.bounds[a][1]}
                        for col in self.columns]
        self.allowed = {}
        for x,y in product(range(self.rank),repeat=2):
            accepted = set()
            for p,(a,b) in enumerate(zip(self.columns[x],self.columns[y],strict=True)):
                out = math[a*k+b] if self.side==0 else math[b*k+a]
                if out!=self.bounds[a][0]:
                    accepted.add(p)
            self.allowed[x,y] = accepted
        self.roots = [independent_pack(r,k) for r in self.columns]
        self.k,self.primitive = k,math

    def feasible(self,positions,values,head):
        truth = dict(zip(positions,values,strict=True))
        decode = {p:self.bounds[self.columns[head][p]] for p in truth}
        bad = {p for p,q in truth.items() if q not in decode[p]}
        if bad:
            return "incompatible_value",bad,set()
        positives = {p for p,q in truth.items() if q!=decode[p][0]}
        zeros = truth.keys()-positives
        edges = {pair for pair,field in self.allowed.items() if positives<=field}
        reach = {head}
        while True:
            new = reach | {b for a,b in edges if a in reach}
            if new==reach:
                break
            reach = new
        induced = {(a,b) for a,b in edges if a in reach}
        candidate = self.support[head].intersection(*(self.allowed[pair] for pair in induced))
        missing = positives-candidate
        forced = zeros&candidate
        if missing:
            return "missing_positive",missing,induced
        if forced:
            return "forced_nonzero",forced,induced
        return "member",set(),induced

    def check(self,raw,positions,values):
        if raw["status"]=="member":
            h = raw["head"]
            status,_,all_edges = self.feasible(positions,values,h)
            require(status=="member" and set(map(tuple,raw["edges"]))==all_edges,"Incorrect maximal rooted graph")
            syntax = raw["term"]
            require(source_head(syntax,self.side)==h,"Incorrect recorded root")
            proved = word(syntax,self.roots,self.k,self.primitive)
            require(all(value(proved,p)==v for p,v in zip(positions,values,strict=True)),
                    "Primitive witness does not realize its query")
            return True
        require(raw["status"]=="nonmember" and sorted(r[0] for r in raw["objections"])==list(range(self.rank)),
                "A negative certificate does not cover every anchor")
        for h,reason,p in raw["objections"]:
            checked,failures,_ = self.feasible(positions,values,h)
            require(checked==reason and p in failures,"An obstruction failed independent verification")
        return False


def projected_closure(math,k,field):
    """Plain tuple saturation for the small independent projected controls."""
    seeds = list(zip(*field,strict=True))
    found = set(seeds)
    order = list(dict.fromkeys(seeds))
    for i,a in enumerate(order):
        for j in range(i+1):
            b = order[j]
            variants = ((a,b),(b,a)) if i!=j else ((a,a),)
            for x,y in variants:
                result = tuple(math[k*u+v] for u,v in zip(x,y,strict=True))
                if result not in found:
                    found.add(result)
                    order.append(result)
    return found


def regenerate(k,math,grid,law):
    random = Random(P["seed"])
    head_fields = list(zip(*grid,strict=True))
    seeds = [independent_pack(row,k) for row in head_fields]
    seen = set()
    challenges = []

    def expression(n):
        if n==0:
            return random.randrange(P["rank"])
        left = random.randrange(n)
        return [0,expression(left),expression(n-1-left)]

    for _ in range(P["attempt_cap"]):
        term = expression(random.randint(P["term_nodes_min"],P["term_nodes_max"]))
        semantic = word(term,seeds,k,math)
        head = source_head(term,law["side"])
        side = head_fields[head]
        values = [value(semantic,i) for i in range(len(grid))]
        if semantic in seen or all(v==law["bounds"][a][0] for a,v in zip(side,values,strict=True)):
            continue
        seen.add(semantic)
        mutable = [p for p,a in enumerate(side) if len(set(law["bounds"][a]))==2]
        p = random.choice(mutable)
        partial = sorted([p]+random.sample([j for j in range(len(grid)) if j!=p],P["partial_width"]-1))
        lo,hi = law["bounds"][side[p]]
        challenges.append({"head":head,"term":term,"values":values,"mutated":p,
                           "changed":hi if values[p]==lo else lo,"partial":partial})
        if len(challenges)==P["scenarios"]:
            return challenges
    raise ValueError("Independent challenge budget exhausted")


def exact_families(k,math,previous_archive,previous_learning,law):
    earlier,_ = inherited()
    fields = derive_fields(earlier,k,previous_learning)
    clean = {}
    for name in ("full5","generated6"):
        field = fields[name]
        result = previous_archive[name]["factored"]["raw"]
        reference = check_complete(k,math,field,result,law["side"])
        independent = IndependentGraph(k,math,field,law)
        positions = list(range(len(field)))
        for row in reference:
            values = [value(row,p) for p in positions]
            require(any(independent.feasible(positions,values,h)[0]=="member"
                        for h in range(len(field[0]))),"An earlier exact term is missing from the new family")
        clean[name] = len(reference)
    return clean


def clock(values):
    return {"min":min(values),"median":median(values),"max":max(values)}


def check_implications(engine,samples,certificates,implications):
    bank = {}
    checked = 0
    for i,(sample,trace) in enumerate(zip(samples[:32],certificates[:32],strict=True)):
        edited = sample["values"].copy()
        edited[sample["mutated"]] = sample["changed"]
        graph = trace["full_variant"]
        if graph["status"]!="nonmember":
            continue
        for h,reason,t in graph["objections"]:
            if reason!="forced_nonzero":
                continue
            bounds = [engine.bounds[a] for a in engine.columns[h]]
            live = [j for j,x in enumerate(edited) if x!=bounds[j][0]]

            def fails(antecedent):
                values = [bounds[p][1] for p in antecedent]+[bounds[t][0]]
                return engine.feasible(antecedent+[t],values,h)[0]=="forced_nonzero"

            for p in live.copy():
                shortened = [q for q in live if q!=p]
                if fails(shortened):
                    live = shortened
                checked += 1
            require(fails(live) and all(not fails([q for q in live if q!=p]) for p in live),
                    "An acquired implication is invalid or not deletion-minimal")
            premise = [bounds[p][1] for p in live]
            require(engine.feasible(live,premise,h)[0]=="member","An acquired implication was vacuous")
            bank.setdefault((h,tuple(live),t),i)
    rules = [{"head":h,"premises":list(p),"target":t,"source":i} for (h,p,t),i in bank.items()]
    require(implications["rules"]==rules and implications["attempts"]==checked,
            "The acquired laws or search accounting were not reproduced")
    held = []
    for sample in samples[32:]:
        changed = sample["values"].copy()
        changed[sample["mutated"]] = sample["changed"]
        both = {}
        for key,values in (("original",sample["values"]),("variant",changed)):
            compatible = []
            excluded = {}
            for h,col in enumerate(engine.columns):
                if any(v not in engine.bounds[a] for a,v in zip(col,values,strict=True)):
                    continue
                compatible.append(h)
                for j,r in enumerate(rules):
                    if (r["head"]==h and values[r["target"]]==engine.bounds[col[r["target"]]][0]
                        and all(values[p]==engine.bounds[col[p]][1] for p in r["premises"])):
                        excluded[str(h)] = j
                        break
            both[key] = {"compatible":compatible,"excluded":excluded,
                         "decided_nonmember":len(excluded)==len(compatible)}
        require(not both["original"]["excluded"],"A valid held-out term violated an implication")
        held.append(both)
    require(held==implications["held"],"Held-out rule application changed")
    return {"rules":len(rules),"premise_sizes":clock([len(r["premises"]) for r in rules]),
            "induction_queries":checked,"held_scenarios":len(held),
            "held_variant_heads_excluded":sum(len(r["variant"]["excluded"]) for r in held),
            "held_variants_decided":sum(r["variant"]["decided_nonmember"] for r in held),
            "timing":implications["timing"]}


def report(native,controls,parity,implications):
    start,wall = process_time_ns(),perf_counter_ns()
    k,primitives = make_prims(WORLD)
    require(len(primitives)==1 and primitives[0][1]==2,"Wrong primitive")
    primitive = [v for row in primitives[0][2] for v in row]
    old = source()
    law = verify_law(k,primitive,old,native)
    grid = list(product(range(k),repeat=P["rank"]))
    require(native["field_width"]==len(grid),"Full scope changed")
    samples = regenerate(k,primitive,grid,law)
    require(samples==native["scenarios"],"The native challenges do not reproduce")
    shape = old["field"]
    tiny = [grid[i] for i in shape["pools"][shape["chosen"]]["points"][:P["calibration_width"]]]
    control = controls["raw"]
    truth = projected_closure(primitive,k,tiny)
    states = {i for i,row in enumerate(product(range(k),repeat=len(tiny))) if row in truth}
    require(sorted(states)==native["calibration"] and control["calibration"]["states"]==len(truth)
            and control["calibration"]["work"]==len(truth)**2,"Exhaustive small calibration failed")
    independent = IndependentGraph(k,primitive,grid,law)

    results = {}
    work = 0
    certificate_nodes = []
    for sample,observed,prior in zip(samples,native["queries"]["raw"],control["queries"],strict=True):
        changed = sample["values"].copy()
        changed[sample["mutated"]] = sample["changed"]
        partial = sample["partial"]
        closure = projected_closure(primitive,k,[grid[p] for p in partial])
        work += len(closure)**2
        for scope,addresses in (("full",list(range(len(grid)))),("partial",partial)):
            for kind,row in (("original",sample["values"]),("variant",changed)):
                q = scope+"_"+kind
                c = observed[q]
                v = tuple(row[p] for p in addresses)
                member = independent.check(c,addresses,v)
                statistics = results.setdefault(q,Counter())
                statistics["members"] += member
                statistics["certified_nonmembers"] += not member
                if not member:
                    require(any(reason!="incompatible_value" for _,reason,_ in c["objections"]),
                            "The altered query lost its generating head")
                    statistics["needs_structural_obstruction"] += 1
                if scope=="full":
                    for comparison,found in prior[q].items():
                        require(not found or member,"Capped construction found a refuted candidate")
                        statistics[comparison+"_positive_sightings"] += found
                else:
                    answer = prior[q]
                    require(answer=={"member":v in closure,"status":"complete","states":len(closure),
                                     "work":len(closure)**2} and member==(v in closure),
                            "Independent projected closure disagrees")
                if member:
                    def size(t):
                        return 0 if isinstance(t,int) else 1+size(t[1])+size(t[2])
                    certificate_nodes.append(size(c["term"]))
    require(parity["raw"]=={"cases":len(samples),"organized_fields":len(samples),"scope_cost":work},
            "Reused context primitive accounting differs")
    prior_bytes = (ROOT/"fkc022/results/run.zip").read_bytes()
    require(sha256(prior_bytes).hexdigest()==E1["native_source_sha256"],"Source archive changed")
    with ZipFile(BytesIO(prior_bytes)) as f:
        old_frontier = json.loads(f.read("frontier.json"))
    require(control["full"]==old_frontier["full6"]["direct"]["raw"] and
            control["factored"]==old_frontier["full6"]["factored"]["raw"],"Frozen full-scope controls changed")
    cross = exact_families(k,primitive,old_frontier,old,law)
    derived = check_implications(independent,samples,native["queries"]["raw"],implications)
    result = {"learned":law,"fresh_reconstruction_agrees":True,"primitive_controls":control,
              "answers":results,"witness_binary_node_counts":clock(certificate_nodes),
              "exact_archived_positive_calibration":cross,
              "representation":native["representation"],"downstream_implications":derived,"native_timing":native["timing"],
              "query_timing":{name:clock([row["queries"][name] for row in native["queries"]["timing"]])
                              for name in ("cpu_ns","wall_ns")},"baseline_timing":controls["timing"],
              "partial_parity_timing":{phase:{name:clock([row[phase][name] for row in parity["timing"]])
                                  for name in ("cpu_ns","wall_ns")} for phase in parity["timing"][0]}}
    result["assessment"] = {"cpu_ns":process_time_ns()-start,"wall_ns":perf_counter_ns()-wall}
    return result


def archive(path):
    names = ["native.json","controls.json","parity.json","implications.json"]
    with ZipFile(path) as z:
        require(sorted(z.namelist())==sorted(names) and z.testzip() is None,"Invalid archive")
        return [json.loads(z.read(f)) for f in names]


def verify():
    directory = PHASE/"results"
    for line in (directory/"SHA256SUMS").read_text(encoding="ascii").splitlines():
        expected,name = line.split()
        require(sha256((directory/name).read_bytes()).hexdigest()==expected,f"Digest mismatch for {name}")
    actual = report(*archive(directory/"run.zip"))
    committed = json.loads((directory/"summary.json").read_bytes())
    actual.pop("assessment")
    committed.pop("assessment")
    require(json.loads(json.dumps(actual))==committed,"The independent scientific readout changed")
    print("Verified both structural laws, all constructive witnesses and obstructions, and exact projected controls.")


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--archive",type=Path)
    a.add_argument("--out",type=Path)
    args = a.parse_args()
    if args.archive is None:
        verify()
    else:
        dump(args.out,report(*archive(args.archive)))
