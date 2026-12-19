from analyze import check_records, paired, quantiles, runtime_versions, score


def test_check_records_per_device():
    checks = {"structure": {f"d{d}": dict(file=f"checks/00_structure_x{d}.json", attempt=5, ids=[],
                                          result=dict(device=d, data=dict(ok=True, torch="t", gpu="g")))
                            for d in (0, 1)},
              "gate1": {"d0": dict(file="checks/01_gate1_xd0.json", attempt=5, ids=[],
                                   result=dict(device=0, data=dict(ok=False)))}}
    records, summary = check_records({}, checks)
    assert summary["ok"] == {"structure": {"d0": True, "d1": True}, "gate1": {"d0": False}}
    assert summary["all_flagged_ok"] is False
    assert runtime_versions(records) == {"d0": dict(torch="t", gpu="g"), "d1": dict(torch="t", gpu="g")}


def test_quantiles_linear():
    q = quantiles([4, 1, None, 3, 2])
    assert (q["n"], q["min"], q["q25"], q["median"], q["max"], q["mean"]) == (4, 1, 1.75, 2.5, 4, 2.5)
    assert quantiles([]) == dict(n=0)


def test_paired_binary_and_missing():
    x = dict(a=True, b=False, c=True, d=True)
    y = dict(a=False, b=True, c=True, d=None)
    p = paired(x, y, ["a", "b", "c", "d"])
    assert (p["n"], p["x_gt_y"], p["x_lt_y"], p["tie"], p["both"], p["neither"]) == (3, 1, 1, 1, 1, 0)
    assert p["mean_diff"] == 0


def test_score_exp2_rule():
    protocol = dict(rows=[dict(example_id="a", final_answer=-3), dict(example_id="b", final_answer=0)])
    assert score(protocol, dict(X=dict(a=-3, b=None))) == dict(X=dict(a=True, b=False))
