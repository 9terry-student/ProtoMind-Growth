# FKC-033 Local Working Rules

- **Foundation:** Pure `{S, K}` combinatory logic only. Re-exports audited reducer/enumerators from `fkc031.sk_core` and structural-flag helpers from `fkc032.sk_core` (zero duplicate reducer code; all dependency files hashed in `code_provenance`). No heterogeneous knowledge fusion.
- **Preservation:** Never modify `FKC-001` through `FKC-032`. All prior frozen verdicts, P2 disclosures, P3 notes, and exploratory records stay untouched.
- **Information boundaries:** Evaluator panels (`U_core`, `U_ext`, `U_hard`, `U5_a3`, `U5_a4`, `RawSK_{<=7}`), Curry–Feys structural flags (`drops`/`dups`/`reorders`/`right_nested`), and `D4` classic combinator inventories are strictly `EVALUATOR_ONLY` and never exposed to any autonomous learner. `E2b` disjoint lineage knockouts are explicitly classified `EVALUATOR_ONLY` offline causal interventions.
- **Three-tier discovery accounting:** Every arm reports `*_gen` (generated distinct), `*_adm` (admitted into active bank at least once), and `*_ret` (retained in final W6 active bank) separately.
- **Non-retroactive freeze:** Lock `registry/*.json` and `REGISTRATION_SHA256SUMS` in Git before implementing code. Freeze `*.py` in Git (`code_or_registry_dirty: false`) before the single confirmatory run. Do not alter thresholds, rerun, or promote exploratory findings to confirmatory verdicts.
- **Verdict honesty:** Preserve all `SUPPORTED`, `NOT_SUPPORTED`, and `UNINFORMATIVE` outcomes (mandatory `actual_utilization_frac >= 0.15` in `5/5` seeds gate on `E3b` Stage-2 transfer).
- **Compute:** CPU only, `0` GPU, `0` gradient. Strict pre-attempt hard-cap stopping (`exec_allocs + max_allocs <= target_budget`).
