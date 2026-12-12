# FKC-074 audit and resumption

Use the exact branch tip and its verified parent, Python 3.13 without optimization, PYTHONHASHSEED=0 and PYTHONDONTWRITEBYTECODE=1. All paths below are from the repository root. Keep the committed originals read-only. The detached mathematical implementations are by the same investigator. They are not an external phase review.

## Check the lock and originals without replaying acquisition

The prospective commit is e9623fd9ec3242b8d5e8dd595f5fc5a169dd4de8. Do not rewrite or regenerate it. At this stage's tip:

```sh
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
sha256sum -c fkc074/results/SHA256SUMS.txt
python3.13 -B - <<'PY'
from fkc074.run import plan_for
from fkc074.source import preserve_guard
from fkc074.controls import synthetic
from fkc074.check_archive import verify
preserve_guard()
print('registered inputs:',len(plan_for('confirmatory')['code_sha256']))
print('synthetic controls:',len(synthetic()))
for c in ('pilot','confirmatory'): print(verify(c))
PY
```

The final read-only archive check is separate from the preregistered assessor. It checks every native ZIP and every member against receipts, source and terminal identities, exact original state and trace bindings, the locked result arithmetic, and the independent map and offspring totals. It does not substitute for mathematical replay.

The original workflow before lock was: reconstruct the archived FKC-073 score ledgers with fkc074.bank, isolate the exploratory alias readout with fkc074.legacy_alias, run the disjoint pilot and controls, seal all results, then commit the registration produced by fkc074.registry.lock. Recompute a single prior record without changing the frozen frame by running `python3.13 -B -m fkc074.bank pilot NEW_SCRATCH 54001` in a fresh scratch directory and comparing that record with the matching row in pilot_prior_frame.json. Its old detached score must agree in full. The matching per-seed legacy_alias command takes the same arguments. Do not invoke either aggregate path over the committed result files. The post-lock historical illustrations in retrospective/ are non-gating and used only earlier pilot data.

## Verified originals are the primary reproducibility source

To repeat only the mathematical checks, use a fresh scratch directory D outside the checkout. Set C to pilot or confirmatory. Each per-seed verifier is CPU and memory intensive. Use one process per seed sequentially on constrained machines. The private owner archive also contains the authenticated replay records for recovery, which can be placed at the corresponding C-replay/SEED path under D with the original binding intact. Leave these out for a full independent mathematical reproof. Never replace a committed original.

```sh
set -eu
: "${D:?fresh scratch outside the checkout}" "${C:?pilot or confirmatory}"
export PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
mkdir -p "$D/$C" "$D/$C-pack" "$D/$C-reports" "$D/$C-results"
python3.13 -B -m fkc074.check_archive "$C" "$D"
for s in $(python3.13 -B -c 'from fkc074.run import plan_for;import sys;print(*plan_for(sys.argv[1])["seeds"])' "$C"); do
  python3.13 -u -B -m fkc074.verify "$C" "$D/$C" "$D/$C-reports/$s.json" "$s"
done
python3.13 -B -m fkc074.collect "$C" "$D/$C-reports" "$D/$C-pack" "$D/$C-results"
python3.13 -B -m fkc074.reference "$C" "$D/$C-reports" "$D/$C-pack" "$D/$C-results/${C}_reference.json"
python3.13 -B -m fkc074.echo "$C" "$D/$C-reports" "$D/$C-pack" "$D/$C-results/${C}_birth_children.json"
```

Compare the ordered native state digests, detached ledgers, scope, H1 status and both secondary tables. Original times are measurements, not deterministic identities. A reproof changes CPU timestamps and therefore also the hashes of the gzip replay records; do not use those hash differences as evidence of a different original proof or state.

At acquisition time the registered entry points were `python3.13 -u -B -m fkc074.run C NATIVE_DIR SEED` followed by `python3.13 -u -B -m fkc074.archive C NATIVE_DIR PACK_DIR SEED` before per-seed verification. These are recorded for provenance, not a request to rerun any completed lineage. Every terminated block is bound to the signed-off previous state and exact original bytes. A future stage should consume its predecessor's terminal checkpoint and extend only its horizon and review schedule, not the assessor's selected objects.

The sole later reused birth-child key can be checked via `python3.13 -B -m fkc074.older_path OUT_JSON` to a fresh output. This post-lock audit reads the exact native observations from FKC-066 through FKC-074 for the selected seed, checks both historical sources and recorded closed applications from the earlier native cache, and does not run a learner or spend external compute.
