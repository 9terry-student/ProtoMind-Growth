from .routing_audit import score_routes


def test_routing_intervention_changes_branch_only_for_misrouted_rows():
    prior = {"weights": [[0, 1, 0], [0, 0, 1], [0, 1, 0]], "parent": 0}
    active = {"weights": [[0, 2, 0], [0, 0, 1], [0, 1, 0]], "parent": 0}
    checkpoint = {"post": {"state": active, "fallback": prior,
                           "scope": {"boundary": 0, "upper": True}}}
    queries = {
        "prior": [["p0", [1, 0, 1, 0], [1, 1, 1]], ["p1", [2, 0, -1, 0], [2, 2, -1]]],
        "current": [["c0", [1, 0, 1, 0], [2, 2, 1]], ["c1", [2, 0, -1, 0], [4, 4, -1]]],
    }
    scores = score_routes(checkpoint, queries)
    for group in queries:
        assert scores[group]["evaluator_regime_route"] == dict.fromkeys(
            ("A", "B_composed", "B_direct", "C"), 1.0)
        assert scores[group]["deployed"]["B_direct"] == scores[group]["deployed"]["C"] == 1
        assert scores[group]["deployed"]["A"] == scores[group]["deployed"]["B_composed"] == -1


def test_unscoped_path_has_no_regime_oracle_ablation():
    state = {"weights": [[0, 1, 0], [0, 0, 1], [0, 1, 0]], "parent": 0}
    checkpoint = {"post": {"state": state, "fallback": None, "scope": None}}
    rows = [["q0", [1, 0, 1, 0], [1, 1, 1]], ["q1", [2, 0, -1, 0], [2, 2, -1]]]
    scores = score_routes(checkpoint, {"current": rows})["current"]
    assert set(scores) == {"deployed", "active_everywhere"}
    assert scores["deployed"] == scores["active_everywhere"]
