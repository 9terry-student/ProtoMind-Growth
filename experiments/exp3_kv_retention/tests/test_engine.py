import math

from exp3.engine import keep_question, select
from exp3.instances import RID, line_roles, parse_generation, parse_step_line
from exp3.probes import layer_selected
from exp3.stats import summarize


def test_multitoken_result_and_boundary():
    roles = [RID[r] for r in ("ORD","EXPL","OPND","OPR","OPND","EXPL","RES","RES","END")]
    assert select("C",roles,"x",0) == {6,7}
    assert select("K",roles,"x",0) == {6,7,8}
    assert select("D",roles,"x",0) == {0,1,2,3,4,5,8}
    assert select("G",roles,"x",0) == {7,8}
    for name in ("F42","F17","F123"):
        ix = select(name,roles,"x",0)
        assert len(ix) == 2 and ix == select(name,roles,"x",0)


def test_layer_groups():
    depth = 28
    late = [l for l in range(depth) if layer_selected("late", l, depth)]
    assert late == list(range(19, 28))
    assert [l for l in range(depth) if layer_selected("L22-24", l, depth)] == [22, 23, 24]
    assert all(layer_selected(g, l, depth) for g in ("", "head3", "even") for l in range(depth))


def test_suppression_and_mixed_owner_token():
    owners = [-1,0,2,1,-2]
    assert keep_question("I",owners,1) == [True,False,True,True,True]
    assert keep_question("J",owners,1) == [True,True,False,False,True]


def test_qwen3_step_and_answer_parsing():
    line1 = "First, we compute 44 * 2, which equals 88.  \n"
    line2 = "Next, we add 10 to 52, which equals 62.  \n"
    line3 = "Now, we subtract: 340 - 41, which equals 299.  \n"
    assert parse_step_line(line1) == (44, "*", 2, 88)
    assert parse_step_line(line2) == (52, "+", 10, 62)
    assert parse_step_line(line3) == (340, "-", 41, 299)
    for line, res in ((line1, "88"), (line2, "62"), (line3, "299")):
        r = line_roles(line)
        assert r is not None and "".join(c for c, v in zip(line, r) if v == RID["RES"]) == res
        assert r[-1] == RID["END"]
    steps, ans, _ = parse_generation(line1 + "\nAnswer: 88")
    assert steps == [(44, "*", 2, 88)] and ans == 88
    assert parse_generation("Answer: 9\nAnswer: 27")[1] == 27
    for bad in ("Answer: 43.5", "Answer: 43 + 5 = 48", "Answer:\n43", "Not Answer: 43"):
        assert parse_generation(bad)[1] is None


def test_paired_retention_and_stats():
    rows = [dict(id=i,split="dev",level="L2",suite="free",condition=name,correct=correct,
                 failure=None,steps_ok=0,n_steps=1,kept=2,total=4,generated=2,
                 answer_logp=(float("-inf") if name == "C" and i == 0 else -0.5 if name == "C" else None))
            for name,scores in (("A",[1,1,0]),("C",[0,1,1]),("F42",[1,1,0]),("F17",[1,0,0]),("F123",[0,0,0]))
            for i,correct in enumerate(scores)]
    s = summarize(rows)["free"]["dev"]["all"]
    x = s["C"]
    assert x["delta_pp"] == 0 and x["retention"] == .5
    assert x["answer_logp"] == -0.5 and x["answer_logp_n"] == 2 and x["answer_logp_nonfinite"] == 1
    assert math.isclose(s["mean(F)"]["seed_sd_pp"], 100 / 3, rel_tol=1e-5)
    assert "C-B" not in s and "C-mean(F)" in s
    assert summarize(rows)["free"]["dev"]["intervened"]["C"]["n"] == 3
    rows[3] = dict(rows[3], answer_logp=None, answer_logp_nonfinite=True)
    assert summarize(rows)["free"]["dev"]["all"]["C"]["answer_logp_nonfinite"] == 1
