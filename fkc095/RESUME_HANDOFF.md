# FKC-095 | Scientific handoff

Branch research/protomind-fkc-095-reusable-explanations from 12eabe606c88d57ce04afaa5e64b9c1f539a00dc. First design and operational package 5b4e833139e1a7d6935765254719f2faf74d266d. Calibration and assessment 8dc9815faf1404ecce938d5f43b994536a87bd5c. Mature preregistration 9d0011a7322b8b49165fff4286327a7d33589e5d (174 pins, registry/CONFIRMATORY.json SHA-256 c2674e106926dd337eb5d63e23ba6f42e5bc3037fd0acde79307f872163473cd). Verified private registry mirror preceded every mature trajectory. The final private readback is a separate preservation check after this commit. Stable 1.9.0 tree dd1e3f572f408dff9a76d6fb5723de435820b9b5 unchanged.

## Exact continuing witnesses

Use the chosen U *research* witness, neither promotion nor attribution of U's answers to permanent 1.9.0. Keep the C and G comparators immutably, including U/C's equal reference states despite different reasoning. Pilot 92003/92009 end P48, confirmatory 92101/92113/92123/92131/92143/92153 end P96. All six were verified.

* From the repository root check SHA256SUMS.txt, or the individual frozen digests for the files actually read. For each seed, match both the original ZIP and the {seed}/U.json.gz member against results/{cohort}_archive_receipts.json. Decompress to JSON. Check seed, arm, end and state. Its raw state includes the entire prior lineage.
* Check the functional digest via checksum(_strip_wall_clock(state)) against latest and results/{cohort}_resource_and_scope.json native_verified_boundaries.state_digest. Match the formation_head and notebook_head against joint_review.tip and inquiry.tip. Use fkc095.operational.ProtoMindCore.from_checkpoint; require canonical(checkpoint()) byte equality to the original canonical state. Adopt in a new isolated branch, only then extend cfg.periods and cfg.law_refresh_periods. No import of other arms' conclusions or assessor data. No need to rerun earlier work.
* For exact report and tape identities consult results/{cohort}_verification.json; the ZIP for each reproof contains {cohort}-reports/{seed}.json, the raw receipt, summaries and compressed tapes. Controls are separate from empirical observations. The retrospective folder is not an input to any actor. No files in it modify locked semantics.

## Independent reproduction, only if warranted

Use an isolated copy at the exact lock under the registered branch name. CPython 3.13 with assertions enabled. Use an empty, newly chosen WORK directory outside that copy; never overwrite existing files. The source loader checks the exact branch, scope and hashes.

```sh
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
for S in 92101 92113 92123 92131 92143 92153; do
    python3.13 -B -m fkc095.run confirmatory "$WORK" "$S" || exit 1
    for A in U C G; do
        python3.13 -B -m fkc095.replay confirmatory "$WORK" "$S" "$A" || exit 1
    done
    python3.13 -B -m fkc095.verify confirmatory "$WORK" "$S" || exit 1
done
python3.13 -B -m fkc095.collect confirmatory "$WORK"
```

The optional exploratory repeated and terminal scripts take WORK and cohort; the constant and clock modules take the cohort after receipt collection. Use a separate clean copy with the retrospective source files supplied and outputs absent. Same mathematics and digests excluding the clock are required; independent timings, resident sizes and fresh transport hashes need not match.
