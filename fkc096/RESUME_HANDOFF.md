# FKC-096 | Scientific handoff

Branch research/protomind-fkc-096-negative-knowledge-and-inquiry from 8787f77b330d53d6266cac550ae59100fa3ade01. Design and operational package 5c2b30d0d3583596796a1f6528b2463ed2dff17e. Prelock ac44bac4bcaac05bbea5e39c32f3bbb21b350a07. Mature registration d2ce388b567a16fd57c83b48ddec57beb63c895e (176 pins, registry/CONFIRMATORY.json SHA256 aa6b1fae4b9f36e39647b8ff8226ed7be65c789fe5c4c45ce56ff5eb23d953bf). Same-owner exact registration and scope readback at 2026-12-12 16:10:59.121 UTC preceded mature observations at 16:11:17 UTC. Final owner-only bundle verification is separate after this scientific commit. Stable v1.9.0 tree dd1e3f572f408dff9a76d6fb5723de435820b9b5 unchanged.

## Exact recovered evidence, not an architectural promotion

N is the prespecified research witness, not a choice of preferred model. T is the actual turnover comparator that better covered the bounded question space, and an appropriate prospective starting point to test other explanations of the observed restriction. U is the original frozen reference actor of this **research** interval. Pilot 92003/92009 end P56; six continuing histories 92101, 92113, 92123, 92131, 92143, 92153 end P112. Do not re-execute old periods on continuation.

1. In the repository root verify the hashes in fkc096/SHA256SUMS.txt, or check the frozen digests of every actual input. For each seed match the original ZIP and its {seed}/{arm}.json.gz member to results/{cohort}_archive_receipts.json. Decompress to JSON. Validate seed, end, arm, candidate mode and state. Each original holds the full prior history.
2. The functional checksum of _strip_wall_clock(state) must match latest and the matching seed in results/{cohort}_resource_and_scope.json all_verified_boundaries[...][arm]. Confirm the same object's formation_head and notebook_head from joint_review.tip and inquiry.tip. The N selection is also recorded under native_verified_boundaries. Read N and T using fkc096.operational.ProtoMindCore.from_checkpoint, U using fkc095.operational.ProtoMindCore.from_checkpoint. Require canonical(checkpoint()) byte equality to the original canonical state. Only on an isolated new branch extend cfg.periods and cfg.law_refresh_periods. No transfer of conclusions from other arms or from an analyst.
3. The separate reproof ZIP contains {cohort}-reports/{seed}.json, the original receipt, per-arm summaries and compressed reconstruction tapes. Exact source identities and timing costs are in results. No prospective criterion uses the post hoc analyses in retrospective.

## Reproduction, only when warranted

Use a separate clean checkout of the registered commit under the registered branch name. Require CPython 3.13 with assertions enabled and a newly chosen empty WORK directory outside that tree. Do not overwrite a sealed result.

```sh
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
for S in 92101 92113 92123 92131 92143 92153; do
    python3.13 -B -m fkc096.run confirmatory "$WORK" "$S" || exit 1
    for A in N T U; do
        python3.13 -B -m fkc096.replay confirmatory "$WORK" "$S" "$A" || exit 1
    done
    python3.13 -B -m fkc096.verify confirmatory "$WORK" "$S" || exit 1
done
python3.13 -B -m fkc096.collect confirmatory "$WORK"
```

The optional retrospective modules can use an independent output directory, e.g. python3.13 -B -m fkc096.retrospective.visibility confirmatory "$WORK" observed (or seam), .matched "$WORK", .contrast "$WORK", and .calibrate_idea pilot "$WORK" for the detached pilot-only feasibility check. Do not turn a diagnostic into training data. Expect execution results and functional hashes, not clock bytes, machine costs or fresh transport hashes, to reproduce.
