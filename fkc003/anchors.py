"""Post hoc evaluator-only checks of known inference and theory gaps."""
import argparse
from itertools import product
import json
from pathlib import Path
from time import process_time_ns

import numpy as np

from fkc001.core.instances import make_prims
from fkc001.evaluator.gt import IndependentSemantics, KNOWN_BASES, parse
from fkc002.evaluator.assess import bank_world

from .replay import load_run, manifest_hashes


SQUAG = "T3_021210102"


def hall_table():
    # Elhamdadi, arXiv:1209.6518, section 4. Negate the exponent-three
    # loop sum to get the binary operation on its Steiner triples.
    points = np.asarray(list(product(range(3), repeat=4)), dtype=np.int64)
    x, y = points[:, None, :], points[None, :, :]
    summed = x + y
    summed[:, :, 0] += (x[:, :, 1] - y[:, :, 1]) * (
        x[:, :, 2] * y[:, :, 3] - x[:, :, 3] * y[:, :, 2])
    table = ((-summed) % 3) @ np.array([27, 9, 3, 1])
    labels = np.arange(81)
    a, b, c = np.ix_(labels, labels, labels)
    if (not np.array_equal(table, table.T) or not np.array_equal(np.diag(table), labels)
            or not np.all(table[a, table[a, b]] == b)
            or not np.all(table[a, table[b, c]] == table[table[a, b], table[a, c]])):
        raise ValueError("The table failed exhaustive Steiner or distributivity verification")
    # Each left translation is an automorphism by distributivity and the
    # involution check. Commutativity and involution give transitivity:
    # the translation by a*0 sends a to 0. So fixing one variable at 0
    # preserves validity of identities in the constant-free signature.
    return table


def hall_counterexamples(table):
    checked = {}

    def counterexample(l, r):
        key = tuple(sorted((json.dumps(l, separators=(",", ":")), json.dumps(r, separators=(",", ":")))))
        if key in checked:
            return checked[key]
        sem = IndependentSemantics(81, [("f", 2, table)], [])
        variables = sorted(sem.nvars(l) | sem.nvars(r))
        if not 1 <= len(variables) <= 4:
            raise ValueError("Hall evaluator is bounded to one through four variables")
        grid = np.arange(81 ** (len(variables) - 1), dtype=np.int64)
        env = {variables[0]: 0}
        for i, v in enumerate(variables[1:], 1):
            env[v] = grid // 81 ** (len(variables) - i - 1) % 81

        def ev(term):
            if isinstance(term, int):
                return env[term]
            op, left, right = term
            if op != 0:
                raise ValueError("The verified translation argument requires the pure binary signature")
            return table[ev(left), ev(right)]

        diff = np.flatnonzero(np.broadcast_to(ev(l) != ev(r), grid.shape))
        witness = None
        if diff.size:
            assignment = [0] * (variables[-1] + 1)
            for v in variables[1:]:
                assignment[v] = int(env[v][diff[0]])
            if sem.val(l, assignment) == sem.val(r, assignment):
                raise ValueError("Independent pointwise evaluation rejected a witness")
            witness = assignment
        checked[key] = witness
        return witness

    return counterexample


def analyze(raw, replay, live):
    t0 = process_time_ns()
    manifest = manifest_hashes()
    out = {"status": "post hoc, evaluator-only", "IMP": {}, "SQUAG": {}}
    counterexample = hall_counterexamples(hall_table())
    squag_queries = json.loads((replay / f"{SQUAG}_queries.json").read_bytes())["frontier"]
    k, prims = make_prims(SQUAG)
    target = IndependentSemantics(k, prims, [])
    for s in range(3):
        for base, hist in (("e1/e1", "FKC2"), ("r1/r1", "CONT")):
            snap, sha = load_run(raw, f"{base}_IMP_{hist}_s{s}.json", manifest)
            _, _, bank, _ = bank_world("IMP", snap["concepts"])
            axioms = {
                bank.canonical_law(bank.from_nested(a["lhs"]), bank.from_nested(a["rhs"]))
                for a in snap["laws"] if a["kind"] == "axiom"
            }
            basis = [bank.canonical_law(parse(l, bank, {"f": 0}), parse(r, bank, {"f": 0}))
                     for l, r in KNOWN_BASES["IMP"]]
            score = [law in axioms for law in basis]
            result = json.loads((replay / f"IMP_{hist}_s{s}.json").read_bytes())
            out["IMP"][f"{hist}_s{s}"] = {"sha256": sha, "basis_in_E": score,
                                         "audited_R_misses": len(result["frontier_gap_audit"])}

        snap, sha = load_run(raw, f"e1/e1_{SQUAG}_FKC2_s{s}.json", manifest)
        if snap["concepts"]:
            raise ValueError("The Hall diagnostic assumes a primitive-only snapshot")
        known = [(a["lhs"], a["rhs"]) for key in ("laws", "R", "bridges") for a in snap[key]]
        if any(counterexample(l, r) is not None for l, r in known):
            raise ValueError("The Hall table does not satisfy the shared archival reference")
        result = json.loads((replay / f"{SQUAG}_FKC2_s{s}.json").read_bytes())
        e2 = json.loads((live / f"{SQUAG}_s{s}.json").read_bytes())
        if result["snapshot_sha256"] != sha or e2["snapshot_sha256"] != sha:
            raise ValueError("Diagnostic input snapshots disagree")
        e1_witnesses = {}
        for i in result["frontier_gap_audit"]:
            q = squag_queries[int(i)]
            witness = counterexample(q["left"], q["right"])
            if not q["equal"] or not target.holds(q["left"], q["right"]):
                raise ValueError("E1 query was not independently verified on the target")
            if witness is not None:
                e1_witnesses[i] = witness
        live_witnesses = {}
        for arm, data in e2["arms"].items():
            live_witnesses[arm] = []
            for i, law in enumerate(data["new_laws"]):
                l, r = law["lhs"], law["rhs"]
                if not target.holds(l, r):
                    raise ValueError("E2 law failed independent target semantics")
                witness = counterexample(l, r)
                if witness is not None:
                    live_witnesses[arm].append({"law_index": i, "assignment": witness})
        out["SQUAG"][f"s{s}"] = {"sha256": sha, "archive_equations_checked": len(known),
                                "E1_witnesses": e1_witnesses, "E2_witnesses": live_witnesses}
    out["cpu_ns"] = process_time_ns() - t0
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("replay", type=Path)
    parser.add_argument("live", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = analyze(args.raw, args.replay, args.live)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
