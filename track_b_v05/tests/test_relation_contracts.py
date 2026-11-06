from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from track_b_origin.concepts import Cell
from track_b_origin.persistence import load_checkpoint

from track_b_v05.compare import correspond
from track_b_v05.core import Edge, Relations, independent, shuffled
from track_b_v05.experiment import optimizer_probe, run
from track_b_v05.inspect import inspect


def cells():
    return tuple(Cell(i, 1, i-1, np.zeros(12), 4., np.zeros((13, 6)), (f"node/{i}/0",))
                 for i in range(1, 4))


def test_relation_lifecycle():
    nodes = cells()
    reg = Relations()
    assert not reg.live and not reg.history
    edge = Edge(1, 1, (1, 1), (2, 1), "interaction", "fit/0/1", ("fit/0/1",), ("hold/0/1",),
                ((0.,)*6,)*19, (-1.,)*6, (1.,)*6, .01, {}, "APPROVED")
    with pytest.raises(ValueError, match="predictive evidence"):
        reg.record(replace(edge, method="coactivation"), nodes)
    reg.record(edge, nodes)
    reg.protected.add(edge.token)
    with pytest.raises(ValueError, match="Protected"):
        reg.retire(1)
    updated = (replace(nodes[0], revision=2), *nodes[1:])
    assert not reg.approved(updated)
    reg.invalidate(updated)
    assert reg.events[-1]["state"] == "HOLD"
    revised = replace(edge, revision=2, parent=edge.token, source=(1, 2))
    reg.record(revised, updated)
    assert reg.approved(updated) == (revised,)
    assert reg.history[(1, 1)] == edge
    shuffled_edge, = shuffled((revised,), updated, {}, 3)
    assert shuffled_edge.coefficients == revised.coefficients
    assert (shuffled_edge.source, shuffled_edge.target) != (revised.source, revised.target)
    reg.retire(1)
    assert not reg.live and len(reg.history) == 2


def test_partitions_use_episodes_and_structure_uses_function():
    with pytest.raises(ValueError, match="Overlapping"):
        independent(("fit/0/1",), ("fit/0/2",))
    match, _ = correspond({(1, 1): (3, np.ones(6))},
                          {(9, 2): (3, np.ones(6)), (1, 1): (3, np.zeros(6))})
    assert match == {(1, 1): (9, 2)}


def test_evidence_learned_end_to_end(tmp_path):
    torch.set_num_threads(1)
    from track_b_v05 import experiment

    # Reduce only the number of evaluation scenarios. All learning uses actual episodes.
    scenario_factory = experiment.scenarios
    original = experiment.scenarios
    try:
        experiment.scenarios = lambda k,s,n,h: scenario_factory(k,s,min(n,2),h)
        run("E5", (113, 9701), tmp_path, stop=True)
        result = run("E5", (113, 9701), tmp_path, resume=True)
    finally:
        experiment.scenarios = original
    assert result["initial"] == dict(concepts=0, edges=0, external_relationships=0)
    assert result["resumed"] and result["edges"].get("APPROVED", 0) >= 1
    assert result["cost"]["backbone_updates"] == 96
    budgets = result["cost"]["planning_budget"]
    assert budgets["node"]["prediction_rows"] == budgets["graph"]["prediction_rows"]
    assert result["planning"]["node"] == result["planning"]["disabled"]
    plans = json.loads((tmp_path/"planning.json").read_text(encoding="utf-8"))
    assert all(r["reachable"] == r["arms"]["oracle"]["success"] for r in plans)
    for row in plans:
        assert row["arms"]["node"]["actual"] == row["arms"]["disabled"]["actual"]
    graph = json.loads((tmp_path/"functional_graph.json").read_text(encoding="utf-8"))
    edge = next(e for e in graph["edges"] if e["status"]=="APPROVED")
    assert set(edge["fit_ids"]).isdisjoint(edge["hold_ids"])
    entry = inspect(tmp_path, experience=edge["fit_ids"][0])
    assert entry["role"] == "edge_fit"
    assert len(inspect(tmp_path, identity=edge["identity"])["endpoint_nodes"]) == 2
    assert any(i.get("prediction_changed",0) for i in graph["interventions"])
    state = load_checkpoint(tmp_path/"graph_checkpoint.pt", "cpu")
    assert optimizer_probe(state["model"], "cpu")["independent"]
    if torch.cuda.is_available():
        assert optimizer_probe(state["model"], "cuda:0")["devices"] == ["cuda:0"]


def test_core_does_not_import_simulator():
    import ast
    from track_b_v05 import core, planning

    for module in (core, planning):
        tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
        imports = [n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
        assert all(not i.endswith(("worlds", "sensor_env")) for i in imports)
        assert not any(n.level and n.module=="environment" for n in ast.walk(tree)
                       if isinstance(n, ast.ImportFrom))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA checkpoint entry point")
def test_cuda_checkpoint_entry_point(tmp_path):
    from track_b_v05 import experiment

    torch.set_num_threads(1)
    args = ("E5", (113, 9701), tmp_path, "cuda:0")
    assert experiment.run(*args, stop=True) is None
    saved = load_checkpoint(tmp_path/"checkpoint.pt", "cuda:0")
    assert saved["model"]["updates"] == 96
    probe = optimizer_probe(saved["model"], "cuda:0")
    assert probe["equal"] and probe["independent"]
    assert probe["devices"] == ["cuda:0"]
