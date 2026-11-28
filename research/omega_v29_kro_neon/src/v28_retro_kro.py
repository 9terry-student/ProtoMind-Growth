"""Retrospective A1 analysis of archived v2.8 crgMain001 K1 lifetimes (read-only).

python v28_retro_kro.py <path to extracted CRG_CPU_DEV/runs/crgMain001> > reports/v28_retro.json
"""
import json
import sys
from pathlib import Path

import numpy as np


def main(folder):
    rows = []
    for f in sorted(Path(folder).glob("K1_recursive_chain_matched__CRG__*.json")):
        d = json.loads(f.read_text())
        L = d["native_lifetime"]
        ev = L["events"]
        spawns = [e for e in ev if e["action"] == "SPAWN_REVISION"]
        last = max(e["block"] for e in spawns) if spawns else None
        # slots in use just after the last birth = spawned minus retired-before
        retired = {(e["cid"], e["rev"]) for e in ev if e["action"] == "RETIRE_SHADOW_HOLD"}
        used = len({(e["cid"], e["rev"]) for e in spawns}) - len(retired)
        d2 = [e for e in ev if e["action"] == "PROMOTE_CERTIFIED_IMMUTABLE" and e.get("depth") == 2]
        first_d2 = min((e["block"] for e in d2), default=None)
        after_d2 = [e for e in spawns if first_d2 is not None and e["block"] > first_d2]
        sel = L["selection_log"]
        rows.append({"root": d["root"], "group": "new" if d["root"] >= 95000 else "legacy", "n_spawns": len(spawns),
                     "last_birth_block": last, "slots_in_use_end": used, "slots_full_at_end": used >= 8,
                     "first_depth2_cert": first_d2, "births_after_first_depth2": len(after_d2),
                     "selection_events": len(sel), "last_selection_block": max((s["block"] for s in sel), default=None),
                     "selection_scores_last": sel[-1]["scores"] if sel else None})
    births_late = sum(r["last_birth_block"] is not None and r["last_birth_block"] > 51 for r in rows)
    return {"source": str(folder), "n_roots": len(rows),
            "max_last_birth_block": max(r["last_birth_block"] for r in rows if r["last_birth_block"]),
            "median_last_birth_block": float(np.median([r["last_birth_block"] for r in rows if r["last_birth_block"]])),
            "roots_with_birth_after_block_51": births_late,
            "roots_slots_full": sum(r["slots_full_at_end"] for r in rows),
            "births_in_blocks_52_120_total": 0 if births_late == 0 else None,
            "environment_note": "K1 sample_passive_action is stationary from block 24 (stage3) to 120; no new action region appears.",
            "rows": rows}


if __name__ == "__main__":
    json.dump(main(sys.argv[1]), sys.stdout, indent=1, default=str)
