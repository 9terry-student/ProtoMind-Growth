"""Track B mechanism and evidence tests with fresh synthetic-only inputs."""
from copy import deepcopy

import pytest

from pm_autonomous.c15_spec import SPEC
from pm_autonomous.c15_v2 import PENALTY
from pm_autonomous.c15_worker import common_two, learn_two

from . import core, development as dev


def packet(family="observable_upper"):
    _, initial, public, queries = dev.make_fixture(family, 0)
    spec = SPEC["track2"]
    pre = common_two(initial, {"penalty": PENALTY, "edge_penalty": spec["graph_edge_penalty"]})
    public["events"] = [public["current"][0][0]]
    cfg = {"penalty": PENALTY, **{k: spec[k] for k in ("replay_rows", "recent_old_rows", "validation_margin")}}
    return {"pre": pre, "public": public, "cfg": cfg, "scope_error": spec["event_threshold"],
            "arm": "full", "event": True}, queries


def test_frozen_full_fit_identical():
    inputs, _ = packet()
    before = inputs["pre"]
    expected = learn_two(inputs["public"], before, "11", [0, 1], inputs["cfg"])
    assert core.fit(inputs)["post"]["state"] == expected["post"]


@pytest.mark.parametrize("family,upper", [("observable_upper", True), ("observable_lower", False)])
def test_scope_learns_direction_from_observations(family, upper):
    inputs, queries = packet(family)
    result = core.fit(inputs | {"arm": "scope"})
    fitted = result["post"]
    assert fitted["scope"]["upper"] is upper
    assert fitted["fallback"] == inputs["pre"]
    assert 8 <= len(result["trace"]["fit_ids"]) < 32
    assert dev.metrics(result["pre"], fitted, queries)["scope_error"] < .25


def test_composition_check_changes_deployed_gate():
    inputs, _ = packet()
    composed = core.fit(inputs | {"arm": "compose"})
    trace = composed["trace"]
    assert trace["B_parent_path_revalidated"]
    assert trace["fit_calls"] == 2
    assert trace["decisions"][1]["composed_B_mse"] is not None
    if trace["path"] == "joint_rollback":
        assert composed["post"] == composed["pre"]


def test_scope_falls_back_when_residuals_do_not_separate():
    inputs, _ = packet()
    state = inputs["pre"]["weights"][0]
    rows = [["r"+str(i), [1, 0, i / 16, 0], [state[0]+state[1], 0, 0]] for i in range(32)]
    scope, tried = core.learn_scope(rows, inputs["pre"]["weights"], .75)
    assert tried and scope is None


@pytest.mark.parametrize("field", ("latent_coefficients", "regime", "seed", "query", "oracle"))
def test_core_packet_denies_evaluator_fields(field):
    inputs, _ = packet()
    with pytest.raises(ValueError):
        core.fit(inputs | {field: []})
    with pytest.raises(ValueError):
        core.fit(inputs | {"public": deepcopy(inputs["public"]) | {field: []}})
