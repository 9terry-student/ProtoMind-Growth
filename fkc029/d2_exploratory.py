"""Post-hoc exploratory diagnostic D2: LITERAL_PRIMSIZE vs COMPILED_PRIMSIZE,
COMPILED_PRIMSIZE asymmetry/classic inventory, and wall-matched PRIM_BFS (3.0M allocs).

NOTE: Strictly post-hoc exploratory. Does NOT alter any frozen E1/E2/D1 verdict.
"""
from hashlib import sha256
import json
from pathlib import Path

from .run import _limits
from .sk_learner import build_panels, run_d1_diagnostics, run_learner_arm, run_prim_bfs

HERE = Path(__file__).parent


def run_d2(out_path: Path = HERE / "results/d2_exploratory.json"):
    lim = _limits()
    panels = build_panels(lim)
    lit_ps, _ = run_learner_arm(
        "LITERAL_PRIMSIZE", False, "primsize", 250000, 6, lim, panels, extra_allocs=250000
    )
    cmp_ps, _ = run_learner_arm(
        "COMPILED_PRIMSIZE", True, "primsize", 250000, 6, lim, panels, extra_allocs=250000
    )
    _, cmp_snap = run_learner_arm(
        "COMPILED_PRIMSIZE_SNAP", True, "primsize", 250000, 6, lim, panels
    )
    _, bfs_seen_1500k = run_prim_bfs(250000, 6, lim, panels, extra_allocs=0)
    raw_diag = run_d1_diagnostics(cmp_snap, bfs_seen_1500k, panels, lim, rep_timing=3)
    asym = dict(raw_diag["D1b_asymmetry"])
    asym["u_hard_found_by_compiled_primsize"] = asym.pop("u_hard_found_by_mdl_seed0")
    classics = []
    for row in raw_diag["D1d_evaluator_only_classics"]:
        nr = dict(row)
        nr["found_by_compiled_primsize"] = nr.pop("found_by_compiled_mdl")
        classics.append(nr)
    bfs_3m, _ = run_prim_bfs(1500000, 2, lim, panels, extra_allocs=0)

    payload = {
        "status": "POST-HOC EXPLORATORY (does NOT alter frozen E1/E2/D1 verdicts)",
        "LITERAL_PRIMSIZE": lit_ps,
        "COMPILED_PRIMSIZE": cmp_ps,
        "COMPILED_PRIMSIZE_asymmetry_1500k": asym,
        "COMPILED_PRIMSIZE_classics_eval_only": classics,
        "PRIM_BFS_3M_wall_matched": bfs_3m["final"],
    }
    out_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")

    sums_path = out_path.parent / "SHA256SUMS"
    if sums_path.exists():
        lines = [
            ln for ln in sums_path.read_text(encoding="utf-8").strip().splitlines()
            if not ln.endswith(f"  {out_path.name}")
        ]
        lines.append(f"{sha256(out_path.read_bytes()).hexdigest()}  {out_path.name}")
        sums_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(
        f"D2 OK | LIT_PS={lit_ps['final']['u_hard']} ({lit_ps['extended']['u_hard']}@1.75M, {lit_ps['final']['wall_sec']}s) "
        f"| CMP_PS={cmp_ps['final']['u_hard']} ({cmp_ps['extended']['u_hard']}@1.75M, {cmp_ps['final']['wall_sec']}s) "
        f"| BFS_3M={bfs_3m['final']['u_hard']} ({bfs_3m['final']['wall_sec']}s)"
    )


if __name__ == "__main__":
    run_d2()
