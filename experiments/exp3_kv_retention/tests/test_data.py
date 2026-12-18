import hashlib
import json
from collections import Counter
from pathlib import Path

import pytest

from exp3.data import generate, make_record, verify


DATA = Path(__file__).resolve().parents[1] / "data"
COUNTS = dict(train=2000, dev=400, test=800, test_s17=400, gen_negative=200,
              gen_long=200, gen_unseen_template=200, cf_dev=120, cf_test=540)


def rows(split):
    with (DATA / f"{split}.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def records(split):
    for row in rows(split):
        if split.startswith("cf_"):
            yield row["recipient"]
            yield row["donor"]
        else:
            yield row


@pytest.mark.parametrize("split", COUNTS)
def test_arithmetic_and_spans(split):
    for rec in records(split):
        verify(rec)
        assert rec["answer_text"] == f"Answer: {rec['answer']}"
        assert rec["n_steps"] == len(rec["steps"])
        if split == "gen_long":
            assert rec["n_steps"] in (6, 7)
        assert all(1 <= n["value"] <= 99 for n in rec["nodes"] if n["kind"] == "leaf")
        results = [s["r"] for s in rec["steps"]]
        assert (min(results) < 0) == (split == "gen_negative")
        assert max(map(abs, results)) <= 999
        cursor = 0
        spans = iter(rec["cot_spans"])
        for i, step in enumerate(rec["steps"]):
            ordinal = "First" if i == 0 else "Finally" if i + 1 == len(results) else "Next"
            pieces = (ordinal, ", we compute", " ", str(step["x"]), " " + step["op"],
                      " ", str(step["y"]), ", which equals", " ", str(step["r"]), ".\n")
            for role, text in zip("ORD EXPL SP OPND OPR SP OPND EXPL SP RES END".split(), pieces):
                span = next(spans)
                assert span == dict(step=i, role=role, start=cursor, end=cursor + len(text))
                assert rec["cot"][cursor:span["end"]] == text
                cursor = span["end"]
        assert next(spans, None) is None and cursor == len(rec["cot"])
        expected = [None] * len(rec["expr"])
        for node in reversed(rec["nodes"]):
            start, end = node["span"]
            if node["kind"] == "op":
                expected[start:end] = [node["step"]] * (end - start)
            else:
                assert rec["expr"][start:end] == str(node["value"])
        assert expected == rec["expr_owner_step"]


@pytest.mark.parametrize("template,expression,owners", [
    ("(a+b)*(c+d)", "(1 + 2) * (2 + 3)", [0]*7 + [2]*3 + [1]*7),
    ("((a+b)*c)-d", "((1 + 2) * 2) - 3", [1] + [0]*7 + [1]*5 + [2]*4),
])
def test_owner_boundaries(template, expression, owners):
    r = make_record(template, dict(a=1, b=2, c=2, d=3), "L4", "fixture", 42, "example")
    assert r["expr"] == expression
    assert r["expr_owner_step"] == owners


def test_reject_invalid_expr_and_bad_intermediate():
    rec = make_record("(a+b)*c", dict(a=1, b=2, c=3), "L2", "fixture", 42, "example")
    with pytest.raises(ValueError):
        verify(dict(rec, expr="9/1"))
    rec["steps"][0]["r"] += 1
    with pytest.raises(AssertionError):
        verify(rec)


@pytest.mark.parametrize("split", ["cf_dev", "cf_test"])
def test_counterfactual_layout_and_replacement(split):
    counts = Counter()
    for f in rows(split):
        a, b, j, rel = f["recipient"], f["donor"], f["j"], f["relation"]
        counts[f["level"], rel] += 1
        assert (a["template"] == b["template"]) == (rel != "diff_op")
        s, t = a["steps"][j], b["steps"][j]
        assert a["steps"][:j] == b["steps"][:j]
        assert (s["r"] == t["r"]) == (rel == "same_value")
        assert (s["op"] != t["op"]) == (rel == "diff_op")
        changed = [k for k in ("x", "y") if s[k] != t[k]]
        assert len(changed) == {"cf_value": 1, "same_value": 2, "diff_op": 0}[rel]
        if rel == "same_value":
            assert {s["x"], s["y"]} != {t["x"], t["y"]}
        expr = list(a["expr"])
        for k in changed:
            assert s[k + "_src"].startswith("leaf:")
            lo, hi = a["nodes"][int(s[k + "_src"][5:])]["span"]
            assert hi - lo == len(str(t[k]))
            expr[lo:hi] = str(t[k])
        if rel == "diff_op":
            lo, hi = a["nodes"][s["node"]]["span"]
            expr[lo:hi] = a["expr"][lo:hi].replace(s["op"], t["op"])
        assert "".join(expr) == b["expr"]
        for span, other in zip(a["cot_spans"], b["cot_spans"]):
            assert span == other
            lo, hi = span["start"], span["end"]
            if a["cot"][lo:hi] != b["cot"][lo:hi]:
                assert span["step"] == j and span["role"] in ("OPND", "OPR", "RES")
            if span["step"] == j and span["role"] == "RES":
                break
        else:
            pytest.fail("target result missing")
        consumer = next(i for i, step in enumerate(a["steps"])
                        if f"step:{j}" in (step["x_src"], step["y_src"]))
        assert j < consumer == f["next_consumer_step"]
        assert b["steps"][consumer]["r"] == f["next_result_if_donor"]
        lo, hi = a["nodes"][s["node"]]["span"]
        substituted = a["expr"][:lo] + str(t["r"]) + a["expr"][hi:]
        assert eval(substituted, {"__builtins__": {}}) == f["answer_if_donor_value"] == b["answer"]
        if rel in ("cf_value", "diff_op"):
            assert a["answer"] != b["answer"]
    assert len(counts) == 9 and max(counts.values()) - min(counts.values()) <= 1


def test_leakage_counts_and_balance():
    expressions = {"(4 + 5) * 3", "(6 * 2) - (3 + 4)", "18 + 25", "((2 + 3) * 4) + (5 * 6)"}
    keys, ids = {}, set()
    for split, count in COUNTS.items():
        levels, targets = Counter(), Counter()
        for row in rows(split):
            levels[row["level"]] += 1
            for rec in ([row["recipient"], row["donor"]] if "fid" in row else [row]):
                assert rec["split"] == split and rec["seed"] == (17 if split == "test_s17" else 42)
                assert rec["expr"] not in expressions and rec["id"] not in ids
                expressions.add(rec["expr"])
                ids.add(rec["id"])
                leaves = tuple(n["value"] for n in rec["nodes"] if n["kind"] == "leaf")
                key = rec["template"], leaves
                assert key not in keys
                keys[key] = split, row.get("fid")
                hit = any(s["r"] in leaves for s in rec["steps"][:-1])
                assert hit == rec["flags"]["distractor"]
                targets[rec["level"]] += hit
        assert sum(levels.values()) == count and max(levels.values()) - min(levels.values()) <= 1
        if split in ("train", "dev", "test", "test_s17"):
            for level in ("L2", "L3", "L4"):
                assert targets[level] / levels[level] == .3


def test_byte_identical_regeneration(tmp_path):
    generate(tmp_path)
    manifest = json.loads((DATA / "MANIFEST.json").read_bytes())
    assert manifest["generator_version"] == "exp3-data-v2"
    for name in ["MANIFEST.json", *(f"{s}.jsonl" for s in COUNTS)]:
        digest = hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        assert digest == hashlib.sha256((tmp_path / "data" / name).read_bytes()).hexdigest()
        if name.endswith(".jsonl"):
            assert digest == manifest["splits"][Path(name).stem]["sha256"]
