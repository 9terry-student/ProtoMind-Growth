# FKC-094 | Immutable handoff

Phase only. Origin 331320e5e7be6f2fb434284919fa55ed1f7e118b, operational I from FKC-093. Stable 1.9.0 code tree dd1e3f572f408dff9a76d6fb5723de435820b9b5 was not edited. The research line is research/protomind-fkc-094-gaps-in-acquired-knowledge. Registration commit 55fb45b8ce75af1d24a765254d2c908d63ef78cc, CONFIRMATORY.json SHA-256 4e59c94677f7c405418ee758ed3d24380909ad9bad99d7a5368e816e66a8acf0. Preserve the lock and all predecessor branches. The separate preservation lead checks the final bundle and archive, which do not form part of this scientific verdict.

## Resume from actual experience, not a re-simulation

1. Verify SHA256SUMS.txt from the repository root (or the pinned identities of exactly the files needed). Consult results/{cohort}_archive_receipts.json and results/{cohort}_resource_and_scope.json. The six confirmatory seeds 92101, 92113, 92123, 92131, 92143 and 92153 end at P80. Disjoint pilots 92003 and 92009 end at P40. The chosen continuation witness is G, a **candidate**, not the stable package, nor the I or P control.
2. Verify the raw ZIP digest and member digest of {seed}/G.json.gz. Decompress to the original JSON, check arm, seed and end, use its state as-is. Verify checksum(_strip_wall_clock(state)) against latest and the corresponding native_verified_boundaries state_digest. Verify joint_review.tip and inquiry.tip against formation_head and notebook_head. Use fkc094.operational.ProtoMindCore.from_checkpoint and check the canonical bytes round-trip, including nested prior history, before extending the horizon. Do not splice raw, derived or control answers into it. Extend cfg.periods and cfg.law_refresh_periods in a new research branch, keep every-four-period review and the same primitive basis.
3. Each reproof ZIP includes {cohort}-reports/{seed}.json, the sealed acquisition receipt and all three replay reports and compressed tapes. The proof archive digest is in the same receipts file. The outcome, chronology and resource data are also in results/{cohort}_verification.json and results/{cohort}_resource_and_scope.json. The different post-hoc checkers and data in retrospective/ are never actor inputs.

## Reproduce only if necessary in a clean isolated copy with the registered branch name

Use standard-library CPython 3.13, assertions enabled, PYTHONHASHSEED=0. Use a fresh WORK directory outside this checkout, at the lock, with module imports resolved from the repository root and without altering the branch guards. For a confirmatory reproduction use:

```sh
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
COHORT=confirmatory
for SEED in 92101 92113 92123 92131 92143 92153; do
    python3.13 -B -m fkc094.run "$COHORT" "$WORK" "$SEED" || exit 1
    for MODE in G I P; do
        python3.13 -B -m fkc094.replay "$COHORT" "$WORK" "$SEED" "$MODE" || exit 1
    done
    python3.13 -B -m fkc094.verify "$COHORT" "$WORK" "$SEED" || exit 1
done
python3.13 -B -m fkc094.collect "$COHORT" "$WORK"
```

The explicit loop is essential: the pinned convenience fallback in verify.py would otherwise invoke fkc093.replay, which rejects G at argument parsing. The sealed originals were retained; the loop was used without collecting new physical observations. See retrospective/launcher_evidence.json for each exact failure and subsequent completed checks. No scientific source or registered endpoint was changed. Timing, RSS and ZIP byte identities for independent new runs can differ. Compare the scientific state digests, replay, decisions and provenance, not timing equality. For pilots, use the pilot cohort and corresponding seeds in a separate copy and supply the control report for collection. Do not replay historical work to continue from these verified checkpoints.
