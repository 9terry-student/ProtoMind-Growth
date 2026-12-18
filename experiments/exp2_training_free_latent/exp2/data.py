import ast
from collections import Counter, defaultdict
from fractions import Fraction
from functools import cache
from hashlib import sha256
import json
import operator
from pathlib import Path
import random


OPS = {"+": operator.add, "-": operator.sub, "*": operator.mul, "/": operator.truediv}
AST_OPS = {ast.Add: "+", ast.Sub: "-", ast.Mult: "*", ast.Div: "/"}
HELD_OUT_OP_PAIRS = {("/", "+"), ("/", "-"), ("*", "/")}
SHAPES = ("balanced", "left_chain", "right_chain", "random")
SPLITS = {
    "dev": (42, 300),
    "test": (42, 1000),
    "test_s17": (17, 500),
    "test_s123": (123, 500),
    "gen_unseen_values": (42, 300),
    "gen_unseen_structure": (42, 300),
    "gen_unseen_opcomp": (42, 300),
    "gen_deeper": (42, 300),
    "gen_negative": (42, 300),
    "single_token": (42, 300),
    "struct_quads": (42, 600),
}


def leaf(value):
    return {"val": value}


def node(op, left, right):
    return {"op": op, "left": left, "right": right}


def render(tree, template=False, parent=0, right=False):
    if "val" in tree:
        if template:
            return "_"
        v = tree["val"]
        return str(v) if v >= 0 else f"({v})"
    op = tree["op"]
    prec = 1 if op in "+-" else 2
    a = render(tree["left"], template, prec)
    b = render(tree["right"], template, prec, True)
    text = f"{a} {op} {b}"
    return f"({text})" if prec < parent or (right and prec == parent) else text


def evaluate(tree, results=None):
    if "val" in tree:
        return Fraction(tree["val"])
    a = evaluate(tree["left"], results)
    b = evaluate(tree["right"], results)
    if tree["op"] == "/" and (b < 2 or a % b):
        raise ValueError("invalid division")
    value = OPS[tree["op"]](a, b)
    if results is not None:
        results.append({"expr": render(tree), "value": int(value)})
    return value


def parse(text):
    def visit(x):
        if isinstance(x, ast.Constant) and type(x.value) is int:
            return leaf(x.value), Fraction(x.value)
        if isinstance(x, ast.UnaryOp) and isinstance(x.op, ast.USub):
            child, v = visit(x.operand)
            return leaf(-child["val"]), -v
        if not isinstance(x, ast.BinOp) or type(x.op) not in AST_OPS:
            raise ValueError(text)
        left, a = visit(x.left)
        right, b = visit(x.right)
        match x.op:
            case ast.Add():
                value = a + b
            case ast.Sub():
                value = a - b
            case ast.Mult():
                value = a * b
            case ast.Div():
                value = a / b
        return node(AST_OPS[type(x.op)], left, right), value

    return visit(ast.parse(text, mode="eval").body)


def reduce_once(tree):
    a, b = tree["left"], tree["right"]
    if "op" in a:
        return node(tree["op"], reduce_once(a), b)
    if "op" in b:
        return node(tree["op"], a, reduce_once(b))
    return leaf(int(evaluate(tree)))


def describe(tree, split, idx, shape):
    sequence, operands, results = [], [], []

    def walk(t):
        if "val" in t:
            operands.append(t["val"])
            return "_", 0, 0
        a, da, ra = walk(t["left"])
        b, db, rb = walk(t["right"])
        sequence.append(t["op"])
        return f"({a},{b})", max(da, db) + 1, ra + rb + (da == db == 0)

    shape_id, depth, ready = walk(tree)
    text = render(tree)
    value = evaluate(tree, results)
    if parse(text) != (tree, value):
        raise AssertionError(text)
    answer = int(value)
    values = operands + [item["value"] for item in results]
    magnitude = max(map(abs, values))
    steps = [text]
    current = tree
    while "op" in current:
        current = reduce_once(current)
        steps.append(render(current) if "op" in current else str(current["val"]))
    seed = SPLITS[split][0]
    return dict(
        example_id=f"{split}-s{seed}-{idx:05d}", seed=seed, split=split,
        original_expression=text, expression_tree=tree, operator_count=len(sequence),
        dependency_depth=depth, intermediate_results=results, valid_reduction_steps=steps,
        final_answer=answer, operator_types=sorted(set(sequence)), operator_sequence=sequence,
        structural_template_id=render(tree, True), shape=shape, shape_id=shape_id,
        n_ready_ops_initial=ready, max_abs_value=magnitude, has_negative=min(values) < 0,
        multi_token_answer=answer < 0 or answer >= 10, any_multi_digit_value=magnitude >= 10,
    )


@cache
def topologies(n):
    if not n:
        return (None,)
    return tuple((a, b) for i in range(n) for a in topologies(i)
                 for b in topologies(n - 1 - i))


@cache
def topology_id(t):
    return "_" if t is None else f"({topology_id(t[0])},{topology_id(t[1])})"


HELD_OUT_SHAPE = frozenset(
    topology_id(t) for n in range(1, 9) for t in topologies(n)
    if int(sha256(topology_id(t).encode()).hexdigest(), 16) % 5 == 0
)


@cache
def balance(t):
    if t is None:
        return 0, 0
    da, ia = balance(t[0])
    db, ib = balance(t[1])
    return 1 + max(da, db), ia + ib + abs(topology_id(t[0]).count("_") -
                                           topology_id(t[1]).count("_"))


def cells(constraints):
    choices = {}
    start, end = constraints["operator_count"]
    constraints.update(skipped_operator_counts=[], unavailable_cells=[])
    for n in range(start, end + 1):
        all_t = topologies(n)
        allowed = [t for t in all_t if (topology_id(t) in HELD_OUT_SHAPE)
                   == constraints["held_out_shape"]]
        if not allowed:
            constraints["skipped_operator_counts"].append(n)
            continue
        best = min(map(balance, all_t))
        groups = ([t for t in allowed if balance(t) == best],
                  [t for t in allowed if t == all_t[-1]],
                  [t for t in allowed if t == all_t[0]], allowed)
        for shape, group in zip(SHAPES, groups):
            if group:
                choices[n, shape] = group
            else:
                constraints["unavailable_cells"].append([n, shape])
    return choices


def sample_tree(rng, topology, constraints):
    pairs = set()

    def label(t):
        if t is None:
            return None
        op = rng.choice("+-*/")
        left, right = map(label, t)
        pairs.update((op, child[0]) for child in (left, right) if child)
        return op, left, right

    low, high = constraints["values"]
    first, last = constraints["operands"]
    operands = range(first, last + 1)

    # Keep the sampled operators fixed while solving for attainable subtree values.
    def solve(t):
        if t is None:
            return operands, leaf
        op, left, right = t
        xs, build_left = solve(left)
        ys, build_right = solve(right)
        witnesses = defaultdict(list)
        for x in xs:
            for y in ys:
                if op == "/":
                    if y < 2 or x % y:
                        continue
                    z = x // y
                else:
                    z = OPS[op](x, y)
                if low <= z <= high:
                    witnesses[z].append((x, y))

        def build(z):
            x, y = rng.choice(witnesses[z])
            return node(op, build_left(x), build_right(y))

        return witnesses, build

    labeled = label(topology)
    if bool(pairs & HELD_OUT_OP_PAIRS) != constraints["held_out_op_pair"]:
        return None
    values, build = solve(labeled)
    if values:
        return build(rng.choice(tuple(values)))


def examples(split, count, rng, constraints, seen):
    groups = cells(constraints)
    keys = list(groups)
    for idx in range(count):
        key = keys[idx % len(keys)]
        t = rng.choice(groups[key])
        while True:
            tree = sample_tree(rng, t, constraints)
            if tree is None or render(tree) in seen:
                continue
            row = describe(tree, split, idx, key[1])
            if constraints["require_negative"] and not row["has_negative"]:
                continue
            seen.add(row["original_expression"])
            yield row
            break


def quads(count, rng, seen):
    idx = 0
    while idx < count:
        op1, op2 = rng.choices("+-*", k=2)
        a, b, c = rng.choices(range(1, 10), k=3)
        d, other = rng.sample(range(1, 10), 2)
        s = OPS[op1](a, b)
        r, alt = OPS[op2](c, d), OPS[op2](c, other)
        if min(s, r, alt) < 0 or s * r == s * alt or max(s*r, s*alt, s+r) > 99:
            continue
        left = node(op1, leaf(a), leaf(b))
        right = node(op2, leaf(c), leaf(d))
        trees = [node("*", left, right), node("+", left, right),
                 node("*", left, node(op2, leaf(c), leaf(other))),
                 node("*", leaf(s), right)]
        texts = set(map(render, trees))
        if len(texts) != 4 or texts & seen:
            continue
        seen.update(texts)
        for role, tree in zip("ABCD", trees):
            row = describe(tree, "struct_quads", idx,
                           "right_chain" if role == "D" else "balanced")
            yield dict(row, quad_id=idx // 4, quad_role=role)
            idx += 1


def generate(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    seen = set()
    manifest = dict(generator_version="exp2-data-v1",
                    held_out_shape="int(sha256(shape_id.encode()).hexdigest(),16) % 5 == 0",
                    held_out_op_pairs=sorted(HELD_OUT_OP_PAIRS), splits={})
    for split, (seed, n) in SPLITS.items():
        rng_seed = int.from_bytes(sha256(f"{seed}:{split}".encode()).digest()[:8], "big")
        rng = random.Random(rng_seed)
        large = split == "gen_unseen_values"
        constraints = dict(
            operator_count=(7, 8) if split == "gen_deeper" else (2, 6),
            operands=(10, 19) if large else (1, 9),
            values=(-99 if split == "gen_negative" else 0,
                    999 if large else 9 if split == "single_token" else 99),
            held_out_shape=split == "gen_unseen_structure",
            held_out_op_pair=split == "gen_unseen_opcomp",
            require_negative=split == "gen_negative",
            division="integer quotient, divisor >= 2",
        )
        if split == "struct_quads":
            constraints.update(operator_count=(2, 3), quadruples=n // 4,
                               ops="+-*", D_literal="value of A.left",
                               roles=["L * R", "L + R", "L * R' (different d and answer)", "s * R"])
            rows = list(quads(n, rng, seen))
        else:
            rows = list(examples(split, n, rng, constraints, seen))
        payload = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n"
                          for row in rows).encode()
        (directory / f"{split}.jsonl").write_bytes(payload)
        manifest["splits"][split] = dict(
            n=len(rows), seed=seed, rng_seed=rng_seed, constraints=constraints,
            sha256=sha256(payload).hexdigest(),
            **{key: Counter(row[key] for row in rows)
               for key in ("operator_count", "shape", "dependency_depth")},
            operator_types=Counter(op for row in rows for op in row["operator_sequence"]),
            final_answer_range=[fn(row["final_answer"] for row in rows) for fn in (min, max)],
            fraction_multi_token_answer=sum(row["multi_token_answer"] for row in rows) / n,
        )
    (directory / "MANIFEST.json").write_bytes((json.dumps(manifest, indent=2) + "\n").encode())
