"""Run preserved regression tests with an explicit local official-checkpoint fixture."""
from pathlib import Path
import pytest


class FixtureLocation:
    def pytest_collection_modifyitems(self, items):
        fixture = Path(__file__).resolve().parents[1] / "evidence/formal/E5_seed0/runs/E5-m157-e8101/graph_checkpoint.pt"
        for item in items:
            if hasattr(item.module, "FORMAL_CKPT"):
                item.module.FORMAL_CKPT = fixture


if __name__ == "__main__":
    raise SystemExit(pytest.main([
        "track_b_origin/tests", "track_b_v02/tests", "track_b_v03/tests",
        "track_b_v04/tests", "track_b_v05/tests", "track_b_v06/tests", "track_b_v07/tests",
        "-q", "--junitxml=results/v07_validation.xml"], plugins=[FixtureLocation()]))
