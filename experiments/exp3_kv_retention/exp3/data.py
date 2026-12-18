"""Deterministic arithmetic trees and paired interventions for EXP3."""

import hashlib
import json
import operator
import random
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path


VERSION = "exp3-data-v2"
OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul}
MAIN = {
    "L1": ("a+b", "a-b", "a*b"),
    "L2": ("(a+b)*c", "(a*b)+c", "a+(b*c)"),
    "L3": ("(a+b)*(c+d)", "(a*b)+(c*d)", "(a+b)-(c+d)"),
    "L4": ("((a+b)*c)-d", "((a*b)-c)*d", "(a+(b*c))*d", "((a+b)*(c-d))+e",
           "((a+b)*(c+d))-(e*f)", "(a+b)*((c+d)-(e+f))", "((a+b)*(a-b))+b"),
}
NEGATIVE = {
    "L2": ("(a-b)*c", "(a*b)-c", "a-(b*c)"),
    "L3": ("(a+b)-(c+d)",),
    "L4": tuple(t for t in MAIN["L4"] if "-" in t),
}
LONG = {"L5": ("((a+b)*(c-d))+((e+f)-g)", "((a+b)*(c-d))+((e+f)*(g-h))")}
UNSEEN = {"L3": ("(a-b)*(c+d)", "(a+b)+(c*d)"),
          "L4": ("((a*b)+c)*d", "a*(b+(c*d))")}
SPLITS = {
    "train": (2000, MAIN), "dev": (400, MAIN), "test": (800, MAIN),
    "test_s17": (400, MAIN), "gen_negative": (200, NEGATIVE),
    "gen_long": (200, LONG), "gen_unseen_template": (200, UNSEEN),
}
DEMOS = {"(4 + 5) * 3", "(6 * 2) - (3 + 4)", "18 + 25", "((2 + 3) * 4) + (5 * 6)"}


@lru_cache(None)
def tree(template):
    """Parse the explicit grammar: atom op atom; atom = letter | '(' tree ')'."""
    nodes = []
    chars = iter(template)

    def atom():
        ch = next(chars)
        if ch == "(":
            index = binary(True)
            close = next(chars)
            assert close == ")"
            return index
        assert ch.isalpha()
        nodes.append((ch, None, None, False))
        return len(nodes) - 1

    def binary(paren):
        left, op, right = atom(), next(chars), atom()
        assert op in OPS
        nodes.append((op, left, right, paren))
        return len(nodes) - 1

    binary(False)
    assert next(chars, None) is None
    return tuple(nodes)


def cot_text(steps):
    text, spans = "", []
    for i, s in enumerate(steps):
        ordinal = "First" if not i else "Finally" if i == len(steps) - 1 else "Next"
        for role, piece in (
            ("ORD", ordinal), ("EXPL", ", we compute"), ("SP", " "), ("OPND", str(s["x"])),
            ("OPR", " " + s["op"]), ("SP", " "), ("OPND", str(s["y"])),
            ("EXPL", ", which equals"), ("SP", " "), ("RES", str(s["r"])), ("END", ".\n"),
        ):
            spans.append(dict(step=i, role=role, start=len(text), end=len(text) + len(piece)))
            text += piece
    return text, spans


def evaluate(record, replace_step=None, replacement=None):
    nodes = record["nodes"]

    def visit(index):
        n = nodes[index]
        if n["kind"] == "leaf":
            return n["value"]
        if n["step"] == replace_step:
            return replacement
        return OPS[n["op"]](*(visit(k) for k in n["children"]))

    return visit(len(nodes) - 1)


def verify(record):
    expr = record["expr"]
    if not re.fullmatch(r"^[0-9+\-* ()]+$", expr):
        raise ValueError("Invalid arithmetic expression")
    steps = record["steps"]
    assert evaluate(record) == eval(expr, {"__builtins__": {}}) == record["answer"] == steps[-1]["r"]
    for i, s in enumerate(steps):
        n = record["nodes"][s["node"]]
        assert (n["step"], n["op"], n["value"]) == (i, s["op"], s["r"])
        assert OPS[s["op"]](s["x"], s["y"]) == s["r"]
        for key, index in zip(("x", "y"), n["children"]):
            child = record["nodes"][index]
            assert child["value"] == s[key]
            assert s[key + "_src"] == source(child)


def source(node):
    return f"leaf:{node['id']}" if node["kind"] == "leaf" else f"step:{node['step']}"


def make_record(template, values, level, split, seed, uid, override=None):
    structure = tree(template)
    steps, nodes = [], []
    owners = []
    expr = ""
    tmpl = []

    def emit(piece, owner):
        nonlocal expr
        expr += piece
        owners.extend([owner] * len(piece))

    def render(i, parent):
        symbol, left, right, paren = structure[i]
        start = len(expr)
        if left is None:
            value = values[symbol]
            emit(str(value), parent)
            tmpl.append(symbol)
            nodes.append(dict(id=i, kind="leaf", op=None, value=value, children=[], span=[start, len(expr)]))
            return
        op = (override or {}).get(i, symbol)
        step = indices[i]
        if paren:
            emit("(", step)
            tmpl.append("(")
        render(left, step)
        emit(f" {op} ", step)
        tmpl.append(op)
        render(right, step)
        if paren:
            emit(")", step)
            tmpl.append(")")
        x, y = nodes[left]["value"], nodes[right]["value"]
        r = OPS[op](x, y)
        steps.append(dict(x=x, op=op, y=y, r=r, node=i,
                          x_src=source(nodes[left]), y_src=source(nodes[right])))
        nodes.append(dict(id=i, kind="op", value=r, op=op, children=[left, right],
                          span=[start, len(expr)], step=step))

    indices = {n: j for j, n in enumerate(i for i, t in enumerate(structure) if t[1] is not None)}
    render(len(structure) - 1, None)
    actual_template = "".join(tmpl)
    cot, spans = cot_text(steps)
    leaves = [n["value"] for n in nodes if n["kind"] == "leaf"]
    results = [s["r"] for s in steps]
    distances = [i - int(src[5:]) for i, s in enumerate(steps)
                 for src in (s["x_src"], s["y_src"]) if src.startswith("step:")]
    flags = dict(distractor=bool(set(leaves).intersection(results[:-1])),
                 multi_token_result=any(len(str(r)) >= 2 for r in results[:-1]),
                 max_reuse_distance=max(distances, default=0),
                 repeated_leaf_value=len(set(leaves)) < len(leaves),
                 has_negative=min(results) < 0, nested=bool(re.search(r"\([^()]*\(", actual_template)))
    answer = results[-1]
    record = dict(id=uid, split=split, seed=seed, level=level, template=actual_template,
                  expr=expr, answer=answer, n_steps=len(steps), steps=steps, nodes=nodes,
                  expr_owner_step=owners, cot=cot, answer_text=f"Answer: {answer}",
                  cot_spans=spans, flags=flags)
    verify(record)
    return record


def rng_for(seed, split):
    digest = hashlib.sha256(f"exp3:{seed}:{split}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def draw(rng, template, negative=False, distractor=None):
    structure = tree(template)
    letters = tuple(dict.fromkeys(sym for sym, l, _, _ in structure if l is None))
    while True:
        # Mix digit widths so products survive rejection without losing large leaves.
        values = {k: rng.randint(1, rng.choice((9, 99, 99))) for k in letters}
        nums, results = [], []
        for sym, l, r, _ in structure:
            if l is None:
                nums.append(values[sym])
            else:
                value = OPS[sym](nums[l], nums[r])
                if not (-999 if negative else 0) <= value <= 999:
                    break
                results.append(value)
                nums.append(value)
        else:
            if (min(results) < 0) != negative:
                continue
            if distractor is None or bool(set(values.values()).intersection(results[:-1])) == distractor:
                return values


def key(record):
    return record["template"], tuple(n["value"] for n in record["nodes"] if n["kind"] == "leaf")


class Registry:
    def __init__(self):
        self.exprs = set()
        self.keys = set()

    def accept(self, *records):
        exprs = {r["expr"] for r in records}
        keys = {key(r) for r in records}
        if exprs & DEMOS or exprs & self.exprs or keys & self.keys:
            return False
        assert len(exprs) == len(records)
        self.exprs.update(exprs)
        self.keys.update(keys)
        return True


def ordinary(split, size, levels, registry):
    seed = 17 if split == "test_s17" else 42
    rng = rng_for(seed, split)
    rows = []
    for i, (level, templates) in enumerate(levels.items()):
        n = len(range(i, size, len(levels)))
        pool = list(range(n))
        targets = set()
        if levels is MAIN and level == "L4":
            # Only a=2b gives a distractor here; 3b²+b<=999 permits 18 unique pairs.
            repeated = [k for k in pool if templates[k % len(templates)] == "((a+b)*(a-b))+b"]
            targets.update(rng.sample(repeated, round(n * 18 / 900)))
            pool = [k for k in pool if k not in repeated]
        targets.update(rng.sample(pool, round(.3 * n) - len(targets)))
        for k in range(n):
            template = templates[k % len(templates)]
            uid = f"s{seed}-{split}-{level}-{k:05d}"
            target = k in targets if levels is MAIN and level != "L1" else None
            while True:
                values = draw(rng, template, split == "gen_negative", target)
                rec = make_record(template, values, level, split, seed, uid)
                if registry.accept(rec):
                    rows.append(rec)
                    break
    rng.shuffle(rows)
    return rows


def check_layout(a, b, j, relation):
    s, t = a["steps"][j], b["steps"][j]
    assert not a["flags"]["has_negative"] and not b["flags"]["has_negative"]
    assert (a["template"] == b["template"]) == (relation != "diff_op")
    assert len(a["template"]) == len(b["template"])
    assert (s["op"] != t["op"]) == (relation == "diff_op")
    assert (s["r"] == t["r"]) == (relation == "same_value")
    if relation == "same_value":
        assert {s["x"], s["y"]} != {t["x"], t["y"]}
    changed = [k for k in ("x", "y") if s[k] != t[k]]
    assert len(changed) == {"diff_op": 0, "same_value": 2, "cf_value": 1}[relation]
    allowed = set()
    node = a["nodes"][s["node"]]
    for k in changed:
        assert s[k + "_src"].startswith("leaf:")
        allowed.update(range(*a["nodes"][int(s[k + "_src"][5:])]["span"]))
    if relation == "diff_op":
        allowed.add(a["nodes"][node["children"][0]]["span"][1] + 1)
    assert len(a["expr"]) == len(b["expr"])
    assert all(x == y or i in allowed for i, (x, y) in enumerate(zip(a["expr"], b["expr"])))
    for sa, sb in zip(a["cot_spans"], b["cot_spans"]):
        assert sa == sb
        start, end = sa["start"], sa["end"]
        if sa["step"] != j or sa["role"] not in ("OPND", "OPR", "RES"):
            assert a["cot"][start:end] == b["cot"][start:end]
        if sa["step"] == j and sa["role"] == "RES":
            return
    raise AssertionError("missing target result")


def family(rng, split, level, template, relation, fid, registry):
    structure = tree(template)
    while True:
        values = draw(rng, template)
        a = make_record(template, values, level, split, 42, fid + "-recipient")
        j = rng.choice([i for i, s in enumerate(a["steps"][:-1])
                        if s["x_src"].startswith("leaf:") and s["y_src"].startswith("leaf:")])
        s = a["steps"][j]
        x, y, op = s["x"], s["y"], s["op"]
        left, right = a["nodes"][s["node"]]["children"]
        u, v = structure[left][0], structure[right][0]
        changed, override = values.copy(), {}
        if relation == "diff_op":
            override[s["node"]] = rng.choice([o for o in OPS if o != op])
        elif relation == "cf_value":
            k = rng.choice((u, v))
            changed[k] = rng.randint(1, 9) if values[k] < 10 else rng.randint(10, 99)
        else:
            alternatives = []
            for p in range(1, 100):
                q = s["r"] - p if op == "+" else p - s["r"] if op == "-" else s["r"] // p
                if {p, q} != {x, y} and 1 <= q <= 99 and OPS[op](p, q) == s["r"]:
                    if len(str(p)) == len(str(x)) and len(str(q)) == len(str(y)):
                        alternatives.append((p, q))
            if not alternatives:
                continue
            changed[u], changed[v] = rng.choice(alternatives)
        result = OPS[override.get(s["node"], op)](changed[u], changed[v])
        if len(str(result)) != len(str(s["r"])) or (result == s["r"]) != (relation == "same_value"):
            continue
        b = make_record(template, changed, level, split, 42, fid + "-donor", override)
        if any(not 0 <= t["r"] <= 999 for t in b["steps"]):
            continue
        answer = evaluate(a, j, result)
        if relation in ("cf_value", "diff_op") and answer == a["answer"]:
            continue
        assert answer == b["answer"]
        check_layout(a, b, j, relation)
        if registry.accept(a, b):
            consumer = next(i for i, t in enumerate(a["steps"]) if f"step:{j}" in (t["x_src"], t["y_src"]))
            return dict(fid=fid, split=split, relation=relation, level=level, j=j,
                        recipient=a, donor=b, answer_if_donor_value=answer,
                        next_consumer_step=consumer, next_result_if_donor=b["steps"][consumer]["r"])


def families(split, size, registry):
    rng = rng_for(42, split)
    rows = []
    for level in ("L2", "L3", "L4"):
        # Repeated variables would change leaves outside the intervention.
        templates = [t for t in MAIN[level] if t != "((a+b)*(a-b))+b"]
        for i in range(size // 3):
            relation = ("cf_value", "same_value", "diff_op")[i % 3]
            fid = f"s42-{split}-{level}-{i:05d}"
            rows.append(family(rng, split, level, templates[(i // 3) % len(templates)], relation, fid, registry))
    rng.shuffle(rows)
    return rows


def summarize(rows):
    paired = "fid" in rows[0]
    records = [r[k] for r in rows for k in ("recipient", "donor")] if paired else rows
    recipients = [r["recipient"] for r in rows] if paired else rows
    eligible = [r for r in records if r["level"] in ("L2", "L3", "L4")]
    return dict(count=len(rows), records=len(records), by_level=Counter(r["level"] for r in rows),
                by_template=Counter(r["template"] for r in recipients),
                by_relation=Counter(r["relation"] for r in rows) if paired else {},
                flag_rates={k: sum(r["flags"][k] for r in records) / len(records)
                            for k in records[0]["flags"] if k != "max_reuse_distance"},
                max_reuse_distance=Counter(r["flags"]["max_reuse_distance"] for r in records),
                distractor_L2_L4=sum(r["flags"]["distractor"] for r in eligible) / len(eligible) if eligible else None,
                intermediate_digits=Counter(len(str(abs(s["r"]))) for r in records for s in r["steps"][:-1]))


def generate(root):
    folder = Path(root) / "data"
    folder.mkdir(parents=True, exist_ok=True)
    manifest = dict(generator_version=VERSION, command="python scripts/make_dataset.py --root .", splits={})
    registry = Registry()
    for split, (size, levels) in {**SPLITS, "cf_dev": (120, None), "cf_test": (540, None)}.items():
        rows = ordinary(split, size, levels, registry) if levels else families(split, size, registry)
        path = folder / f"{split}.jsonl"
        payload = b"".join((json.dumps(r, separators=(",", ":")) + "\n").encode() for r in rows)
        path.write_bytes(payload)
        manifest["splits"][split] = dict(**summarize(rows), sha256=hashlib.sha256(payload).hexdigest())
    count = sum(s["records"] for s in manifest["splits"].values())
    assert len(registry.exprs) == count and len(registry.keys) == count
    assert not registry.exprs & DEMOS
    manifest["checks"] = dict(no_shared_expr=True, no_shared_template_leaf_tuple_across_splits=True,
                              no_within_split_duplicate_expr=True, demos_absent=True)
    (folder / "MANIFEST.json").write_bytes((json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode())
    return manifest
