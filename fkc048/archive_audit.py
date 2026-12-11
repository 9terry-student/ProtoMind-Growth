"""Cross-check archived outcomes using only the standard library."""
import argparse
import ast
from collections import Counter
import gzip
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile


def digest(rows):
    return sha256(json.dumps(sorted(rows), separators=(",", ":")).encode()).hexdigest()


def term(node):
    if isinstance(node, ast.Name):
        return ["V", int(node.id.removeprefix("v"))]
    if isinstance(node, ast.Constant):
        return node.value
    return [term(x) for x in node.elts]


def pair(text):
    return [term(ast.parse(t, mode="eval").body) for t in text.split("==")]


def canonical(eq):
    def orient(terms):
        names = {}

        def fmt(t):
            if isinstance(t, int):
                return str(t)
            if t[0] == "V":
                return f"v{names.setdefault(t[1], len(names))}"
            return "(" + ",".join(map(fmt, t)) + ")"

        return "==".join(map(fmt, terms))

    return min(orient(eq), orient(eq[::-1]))


def identities(keys):
    return {canonical(pair(k)) for k in keys}


def audit_arm(archive, item, boundary):
    seed, arm = item["seed"], item["arm"]
    raw = json.loads(gzip.decompress(archive.read(f"{seed}/{arm}.json.gz")))
    saved = json.loads(gzip.decompress(archive.read(f"{seed}/{arm}-boundary.json.gz")))
    assert raw["variant"] == saved["variant"] == arm and raw["seed"] == saved["seed"] == seed
    bk = str(boundary)
    cycle, log = (saved["audit"][bk][name] for name in ("cycle", "revision"))
    held = identities(cycle["active_out_keys"] + cycle["dormant_out_keys"])
    eligible = {}
    for i, e in enumerate(log["decision_log"]):
        k = canonical([e["orig_lhs"], e["orig_rhs"]])
        if e["action"].startswith(("MODIFY_", "DELETE_")) and k not in held:
            eligible.setdefault(k, (i, e))
    assert set(eligible) == set(item["targets"])
    obs = lambda a: {tuple(row) for row in a["final_checkpoint"]["app_cache"] if row[2] is not None}
    all_rows, old = obs(raw), obs(saved)
    assert old <= all_rows
    for name, rows in (("old", old), ("new", all_rows-old), ("all", all_rows), ("empty", set())):
        proof = item["cold_channels"][name]
        assert proof["edges"] == len(rows) and proof["edges_sha256"] == digest(rows)
    totals = Counter()
    for k, (i, e) in eligible.items():
        entry = item["targets"][k]
        assert entry["index"] == i and entry["event"] == e
        actual = []
        for p in sorted(raw["audit"], key=int):
            if int(p) <= boundary:
                continue
            c = raw["audit"][p]["cycle"]
            checks = [
                ("base", identities(c["base_keys"])),
                ("input", identities(c["expansion_input_keys"])),
                ("raw", identities(raw["calls"][p]["raw"].keys())),
                ("modification", {canonical([m["new_lhs"], m["new_rhs"]])
                                  for m in raw["audit"][p]["revision"]["decision_log"]
                                  if m["action"].startswith("MODIFY_")}),
                ("active", identities(c["active_out_keys"])),
                ("dormant", identities(c["dormant_out_keys"])),
            ]
            stages = [stage for stage, eqs in checks if k in eqs]
            if stages:
                actual.append({"period": int(p), "stages": stages})
        assert entry["native"] == actual
        cold = entry["cold"]
        totals["old"] += bool(cold.get("old", {}).get("materialized")) and "new" not in cold
        if e["action"] == "DELETE_ENTAILED_SHORT":
            totals["short"] += 1
            totals["short_unresolved"] += entry["retained_active_proof"]["status"] != "ENTAILED_VERIFIED"
    return {"seed": seed, "arm": arm, "eligible": len(eligible), **totals}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("report", type=Path)
    ap.add_argument("registry", type=Path)
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    report = json.loads(a.report.read_bytes())
    plan = json.loads(a.registry.read_bytes())
    with ZipFile(a.archive) as z:
        assert z.testzip() is None
        rows = [audit_arm(z, item, plan["retirement_period"]) for item in report["arms"]]
    assert {(r["seed"], r["arm"]) for r in rows} == {(s, t) for s in plan["seeds"] for t in plan["arms"]}
    old = sorted({r["seed"] for r in rows if r.get("old")})
    short = sorted({r["seed"] for r in rows if r.get("short")})
    failures = sum(r.get("short_unresolved", 0) for r in rows)
    reg = report["registered"]
    minimum = plan["minimum_lineages"]
    assert reg["H1_observation_stream"] == {"seeds": old, "verdict":
                                          "SUPPORTED" if len(old) >= minimum else "NOT_SUPPORTED"}
    assert reg["H2_short_deletion"] == {"seeds": short, "unresolved": failures,
                                      "cases": sum(r.get("short", 0) for r in rows),
                                      "verdict": ("INSUFFICIENT_OPPORTUNITY" if len(short) < minimum
                                                  else "NOT_SUPPORTED" if failures else "SUPPORTED")}
    output = {"status": "PASSED", "arm_checks": rows, "registered": reg}
    with a.out.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(output, f, sort_keys=True, indent=2)
        f.write("\n")
    print(output["status"], len(rows), reg)


if __name__ == "__main__":
    main()
