from collections import Counter
from hashlib import sha256
import json

import pytest

from exp2.data import evaluate, generate, parse, render


SIZES = dict(dev=300, test=1000, test_s17=500, test_s123=500,
             gen_unseen_values=300, gen_unseen_structure=300, gen_unseen_opcomp=300,
             gen_deeper=300, gen_negative=300, single_token=300, struct_quads=600)


@pytest.fixture(scope="module")
def output(tmp_path_factory):
    path = tmp_path_factory.mktemp("first")
    generate(path)
    return path


@pytest.fixture(scope="module")
def dataset(output):
    return {name: [json.loads(line) for line in (output / f"{name}.jsonl").read_bytes().splitlines()]
            for name in SIZES}


def test_byte_identity_and_manifest(output, tmp_path):
    generate(tmp_path)
    files = {f"{name}.jsonl" for name in SIZES} | {"MANIFEST.json"}
    for path in (output, tmp_path):
        assert {p.name for p in path.iterdir()} == files
    for name in files:
        assert (output / name).read_bytes() == (tmp_path / name).read_bytes()
    manifest = json.loads((output / "MANIFEST.json").read_bytes())
    assert manifest["generator_version"] == "exp2-data-v1"
    for split, n in SIZES.items():
        info = manifest["splits"][split]
        payload = (output / f"{split}.jsonl").read_bytes()
        assert b"\r" not in payload and payload.endswith(b"\n")
        assert info["sha256"] == sha256(payload).hexdigest()
        assert info["n"] == n


@pytest.mark.parametrize("source,canonical,value", [
    ("8 - (3 - 1)", "8 - (3 - 1)", 6),
    ("8 / (4 / 2)", "8 / (4 / 2)", 4),
    ("(8 - 3) - 1", "8 - 3 - 1", 4),
    ("(1 + 2) * (2 + 3)", "(1 + 2) * (2 + 3)", 15),
    ("1 + (2 + 3)", "1 + (2 + 3)", 6),
    ("2 * (-3)", "2 * (-3)", -6),
])
def test_round_trip(source, canonical, value):
    tree, _ = parse(source)
    assert render(tree) == canonical
    assert parse(canonical) == (tree, value)


def postorder(t):
    if "op" in t:
        yield from postorder(t["left"])
        yield from postorder(t["right"])
    yield t


@pytest.mark.parametrize("split", SIZES)
def test_ground_truth_and_steps(dataset, split):
    for row in dataset[split]:
        tree = row["expression_tree"]
        answer = row["final_answer"]
        assert evaluate(tree) == answer
        assert parse(row["original_expression"]) == (tree, answer)
        ops = [t for t in postorder(tree) if "op" in t]
        assert row["operator_sequence"] == [t["op"] for t in ops]
        assert row["intermediate_results"] == [
            {"expr": render(t), "value": evaluate(t)} for t in ops]
        steps = row["valid_reduction_steps"]
        assert len(steps) == len(ops) + 1 == row["operator_count"] + 1
        assert steps[0] == row["original_expression"]
        assert steps[-1] == str(answer)
        expected = tree
        for i, text in enumerate(steps):
            current, value = parse(text)
            assert current == expected and value == answer
            remaining = [t for t in postorder(current) if "op" in t]
            assert len(remaining) == len(ops) - i
            if remaining:
                first = remaining[0]
                v = evaluate(first)
                first.clear()
                first["val"] = int(v)
                expected = current


def test_no_duplicates(dataset):
    assert len({r["original_expression"] for rows in dataset.values() for r in rows}) == sum(SIZES.values())


def topology(t):
    if "val" in t:
        return "_"
    return f"({topology(t['left'])},{topology(t['right'])})"


@pytest.mark.parametrize("split", SIZES)
def test_split_constraints(dataset, split):
    rows = dataset[split]
    assert len(rows) == SIZES[split]
    seed = {"test_s17": 17, "test_s123": 123}.get(split, 42)
    counts = Counter()
    for i, row in enumerate(rows):
        assert row["example_id"] == f"{split}-s{seed}-{i:05d}"
        assert (row["split"], row["seed"]) == (split, seed)
        n = row["operator_count"]
        assert n in (range(7, 9) if split == "gen_deeper" else range(2, 7))
        counts[n, row["shape"]] += 1
        tree = row["expression_tree"]
        shape = topology(tree)
        assert shape == row["shape_id"]
        assert (int(sha256(shape.encode()).hexdigest(), 16) % 5 == 0) == (split == "gen_unseen_structure")
        pairs = set()
        values = []
        for t in postorder(tree):
            if "val" in t:
                if row.get("quad_role") != "D" or t is not tree["left"]:
                    assert t["val"] in (range(10, 20) if split == "gen_unseen_values" else range(1, 10))
                values.append(t["val"])
            else:
                pairs.update((t["op"], t[k].get("op")) for k in ("left", "right"))
                if t["op"] == "/":
                    divisor = evaluate(t["right"])
                    assert divisor >= 2 and evaluate(t["left"]) % divisor == 0
                values.append(evaluate(t))
        assert bool(pairs & {("/", "+"), ("/", "-"), ("*", "/")}) == (split == "gen_unseen_opcomp")
        assert min(values) >= (-99 if split == "gen_negative" else 0)
        assert max(values) <= {"gen_unseen_values": 999, "single_token": 9}.get(split, 99)
        assert (min(values) < 0) == row["has_negative"] == (split == "gen_negative")
        assert row["max_abs_value"] == max(map(abs, values))
        assert row["multi_token_answer"] == (not 0 <= values[-1] <= 9)
        assert row["any_multi_digit_value"] == (max(map(abs, values)) >= 10)
    if split != "struct_quads":
        assert max(counts.values()) - min(counts.values()) <= 1


def test_quad_relationships(dataset):
    rows = dataset["struct_quads"]
    for i in range(0, 600, 4):
        group = rows[i:i+4]
        assert [r["quad_role"] for r in group] == list("ABCD")
        assert len({r["quad_id"] for r in group}) == 1
        a, b, c, d = [r["expression_tree"] for r in group]
        assert a["op"] == c["op"] == d["op"] == "*"
        assert b == dict(a, op="+")
        assert a["left"]["op"] in "+-*" and a["right"]["op"] in "+-*"
        assert c["left"] == a["left"]
        assert dict(c["right"], right=a["right"]["right"]) == a["right"]
        assert evaluate(c) != evaluate(a)
        assert d == dict(a, left={"val": evaluate(a["left"])})
