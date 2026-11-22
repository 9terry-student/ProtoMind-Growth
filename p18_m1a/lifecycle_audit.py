"""Read-only replay of persisted checkpoints, with no changes to scored results."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

from p18_m0_unified.core_unified import digest

from .analysis import suite
from .concepts import ConceptInquiryCore, LIVE
from .worlds import HierarchicalRelationalWorld


def audit(row):
    world = HierarchicalRelationalWorld(row["seed"])
    cp = row["results"]["AFTER_SHIFT"]["m1_checkpoint"]
    core = ConceptInquiryCore.restore(cp)
    a = f"concept:{world.a_probe}:{world.a_output}"
    b = f"relation:{world.b_probe}:{world.b_output}"
    unrelated = f"relation:{world.unrelated_probe}:{world.unrelated}"
    corrupt = copy.deepcopy(cp)
    corrupt["m1a_concepts"]["state"]["next_id"] += 1
    try:
        ConceptInquiryCore.restore(corrupt)
        corruption_rejected = False
    except ValueError:
        corruption_rejected = True
    out = {"seed": row["seed"], "restore_equal": digest(core.checkpoint()) == digest(cp),
           "corruption_rejected": corruption_rejected, "has_previous_snapshot": bool(core.snapshots.get(a))}
    if not core.snapshots.get(a):
        before = copy.deepcopy(core.nodes.get(unrelated))
        core.withdraw_held("EVALUATOR_LIFECYCLE_TEST")
        out.update(unrecovered_source_retracted=core.nodes.get(a, {}).get("status") == "RETRACTED",
                   unrecovered_upper_retracted=core.nodes.get(b, {}).get("status") == "RETRACTED",
                   unrelated_unchanged=before == core.nodes.get(unrelated))
        return out
    changed_context = row["results"]["AFTER_SHIFT"]["validation"]
    original_context = row["results"]["COLD_START"]["test_panel"]
    prev_id = core.nodes[a]["revision_id"]
    unrelated_before = copy.deepcopy(core.nodes[unrelated])
    out["rejects_stale_in_shifted_context"] = not core.rollback(a, changed_context, "UNCHANGED_SHIFTED_CONTEXT")
    out["rollback_on_revalidated_original_context"] = core.rollback(a, original_context, "RESTORED_ORIGINAL_CONTEXT")
    out["rollback_is_new_revision"] = core.nodes[a]["revision_id"] == prev_id + 1
    out["dependent_held_through_rollback"] = core.live_relation(world.b_probe, world.b_output) is None
    out["unrelated_unchanged"] = core.nodes[unrelated] == unrelated_before and unrelated_before["status"] == LIVE
    out["events"] = core.events[-6:]
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", type=Path)
    opts = parser.parse_args()
    print(json.dumps([audit(row) for row in suite(opts.suite)], indent=2))
