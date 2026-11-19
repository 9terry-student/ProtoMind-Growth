"""Execution parameters for the fixed synthetic Cycle 15 V2 fixtures."""

import hashlib
import json
from pathlib import Path


SPEC_PATH = Path(__file__).with_name("c15_spec.json")
# Synthetic byte pin. Formal approval and an independent design lock are separate.
SPEC_SHA256 = "19b206ad0673c7b4ef5ccb95c7d1ace993d99922d40c1bebdde2d7e051ff0649"


def load_spec():
    content = SPEC_PATH.read_bytes()
    if hashlib.sha256(content).hexdigest() != SPEC_SHA256:
        raise ValueError("Cycle 15 V2 synthetic specification SHA-256 mismatch")
    spec = json.loads(content)
    if spec["scope"] != "SYNTHETIC_ONLY" or spec["status"] != "LOCK_PENDING":
        raise ValueError("Cycle 15 V2 runner requires its synthetic-only draft")
    if spec["track1"]["ood_schedule"] != "axis=row_mod_width; sign=positive_on_even_row":
        raise ValueError("unsupported synthetic OOD schedule")
    if (spec["track1"]["rank_tolerance"]
            != "max_matrix_dimension_times_float64_epsilon_times_largest_singular_value"):
        raise ValueError("unsupported synthetic rank tolerance")
    if spec["track2"]["replay_policy"] != "replace_earliest_recent_old_with_last_eligible_archive_then_append_current":
        raise ValueError("unsupported synthetic replay policy")
    return spec


SPEC = load_spec()
