"""Write NOUS_JEPA_R004_RESEARCH_STATUS.json from the recovery analysis. Usage: build_status.py [R004_ROOT]"""
import json, os, sys

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", ".."))
RA = json.load(open(os.path.join(ROOT, "analysis_r004", "R004_RECOVERY_ANALYSIS.json"), encoding="utf-8"))
ex = RA["execution_status"]
assert all(v["complete"] for v in ex.values()), "an experiment is incomplete: " + str({k: v["ok"] for k, v in ex.items()})
status = {
    "study_id": "NOUS-JEPA-FOUNDATION-004",
    "title": "Adaptive Koopman-JEPA x LOOM (NOUS-LOOM-H)",
    "date_kst": "2026-11-30",
    "provenance": "EXTERNAL_RESEARCH_AGENT",
    "approval_used": "G-B independent synthetic-CPU DEV scope (registry/GRADIENT_PATH_REGISTRATION_R004.json, R004-local); recovery under the user's FOUNDATION-004 Final Recovery instruction",
    "status": {
        "implementation": "IMPLEMENTED (NOUS-LOOM-H); registered latent-collapse and admission-failure stop rules NOT implemented (failure log D-1)",
        "experiments": "ALL REGISTERED JOBS COMPLETE (as amended)",
        "evidence": "DEV_ONLY (synthetic CPU)",
        "confirmation": "NOT_RUN",
        "R005": "HANDOFF_WRITTEN_NOT_STARTED",
    },
    "execution_status": ex,
    "recovery": {
        "source_archive_sha256": "412439d25678f9f49c915f5a02e5d467da568916fd3ae94dc58c36f3c4e2a29c",
        "pre_recovery_head": "d712fcf78573e014f8ac9d7ce4359ccfbcf94a34",
        "jobs_run_at_recovery": {"GUARD": 4, "B5": 9},
        "completed_jobs_rerun": 0,
        "environment_change": "Linux cloud -> Windows 11, Python 3.13.2, numpy 2.5.3",
        "model_checkpoints": "none recovered; B-5 .npz files are new outputs of the recovery jobs",
    },
    "registered_outcomes": {h["id"]: h["outcome"] for h in RA["registered"]},
    "actions": {"official_experiments_run": 0, "protected_seeds_used": 0, "official_registry_modified": False,
                "official_branches_merged_or_modified": 0, "confirmation_verdicts": 0, "R005_training_runs": 0},
}
with open(os.path.join(ROOT, "NOUS_JEPA_R004_RESEARCH_STATUS.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(status, f, ensure_ascii=False, indent=1)
print("status written;", sum(v["ok"] for v in ex.values()), "jobs complete")
