# FKC-033 reproduction and handoff

Read `AGENTS.md`, `registry/`, `RESULTS.md`, `REVIEW_RECORD.md`, and `EXECUTION_STATE.md`. All earlier phases (`FKC-001` through `FKC-032`) are preserved unmodified.

## Authoritative files, commits, and checksums

- Parent commit (`FKC-032` pushed): `5a0e42b858083ed9d8354eb318fd6df7b2fba549` on `research/protomind-fkc-032-functional-organization`.
- Active research branch (`FKC-033`, local): `research/protomind-fkc-033-knowledge-organization`.
- Prospective registration commit (`FKC-033`, before code): `488f95fc23955e1e4c5fe4d24926816c82135730`.
- Frozen implementation commit (`FKC-033`, before confirmatory run): `b18342d0f4ee4618f219d0196acc4a8ce0eeb60c` (`code_or_registry_dirty: false`).
- Registration checksums (`fkc033/registry/REGISTRATION_SHA256SUMS`):
  - `0c5e6f616773adcc0f8c9a054455622fd51638f51b6ba2c96746254309c93bf0  E1_ORGANIZATION_DECOMPOSITION.json`
  - `30feeda1a36e2f277d7dca61fcee583b5f7883fb4bc566658d325d2a5c1eab99  E2_FORGETTING_AND_LINEAGES.json`
  - `287abe34a13e052fa3a84277100904233f55ed070247d37449dbf544ad290f44  E3_CUMULATIVE_CAPABILITY.json`
- Frozen code checksums (at `b18342d`, recorded inside `results/summary.json` and `e1.json`):
  - `67067586606febff714fcee19a6b793fcdbc021ae2fdbedfb4d16a7e226312f6  fkc033/sk_core.py`
  - `3f0062ca254803e282d0cb945e4ff49776369393ffb1b3247e500ab64b21ca4b  fkc033/sk_learner.py`
  - `d7b654028ca7e207c1ae9204322d4d6247754ad6e4301cbba7ef2279c7222e40  fkc033/run.py`
  - `40871fc5035f4939d6db1f3adf6fa04392f99db8e59413f70ae4e88b2c4c6f46  fkc033/verify.py`
  - `dfcf9d638ca10170b574fcfd2480538421f4fae72982234ae0a8ecfb2f331c0f  fkc032/sk_core.py`
  - `f6bfdfc5e545f1873a7005c952b85aafb53c9a3e743cdd0d0ebb1a08ddf146f0  fkc031/sk_core.py`
- Frozen results archive (`fkc033/results/SHA256SUMS`, untracked pending confirmation):
  - `03e7be3655551d71afe9345382af69170bae8922c510f411cd4f90a246dbf7b4  run.zip` (`122,791` bytes; `e1.json` `640,532` B, `e2.json` `279,887` B, `e3.json` `112,832` B)
  - `0418b668ba480557c9660753a6265d1e9b026cb60e0db3c326dfdc6180046eb8  summary.json` (`20,649` bytes)

Recorded environment: Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.13.2`, NumPy `2.5.3` (CPU only, zero gradient, `scale = 1.0`).

## Verify frozen records

From `repo/`:

```text
python -u -m fkc033.verify
python -u -m fkc032.verify
python -u -m fkc031.verify
python -u -m fkc030.verify
python -u -m fkc029.verify
python -u -m fkc028.verify
python -u -m pytest fkc002 -q
```

To verify full deterministic replay (~`8 min`, strips volatile clocks including `e1b_wall_clock_matching`):

```text
python -u -m fkc033.run <scratch_raw> --package <scratch_pkg>
python -u -m fkc033.verify fkc033/results --replay <scratch_pkg>/run.zip
```

## Non-retroactive preservation rules

- Do **not** modify `fkc033/registry/`, `fkc033/*.py`, or `fkc033/results/` after confirmatory execution.
- Preserve all `10` frozen FKC-033 verdicts (`8` `SUPPORTED`, `2` `NOT_SUPPORTED`, `0` `UNINFORMATIVE`), all `7` P2 disclosures (including `P2-1` `H2c` direction, `P2-2` `H2a` whole-DAG base rate, and `P2-3` dangling compiled-rule defect), and all `9` P3 notes verbatim.
- Keep `BOUNDED_DUAL_TIER`'s `U_hard` (`[59,66,55,58,62]`, med `59`) and `FIXED_DL12_UNBOUNDED` (`med 50`) strictly labeled as **exploratory observations**, never promoted to confirmatory verdicts.
- Raw scratch output remains in `C:\Users\Home1\.mixdog\data\scratch\s.2f5d0be08c5aeecd\fkc033_confirmatory_out`; stdout log in `C:/Users/Home1/.mixdog/data/scratch/jobs/task-01a2552c-488d-76df-90d4-80052fd4171b.mixdog-30~9.stdout.log`.

## Candidate follow-up directions (for prospective FKC-034 after preservation)

1. **Fix `P2-3` dangling compiled-rule references first:** track reference counts for under-applied `("D", v)` atoms embedded inside active compiled `raw_body` trees (either retain referenced compiled rules as compiled tombstones charged to `effective_retention_nodes`, or inline/unfold `("D", v)` on eviction), and extend `verify_tombstone_bfs` to traverse compiled `raw_body` trees. Re-benchmark bounded retention controls (`RANDOM`, `FIFO`, `DUAL_TIER`, `DL_COMPACT`) cleanly without `lambda_depth` artifacts.
2. **Base-rate-controlled stepping-stone causality (`P2-2`):** replace raw construction-path provenance with matched base-rate controls and counterfactual high-`dl` retention/removal interventions.
3. **Why did `BOUNDED_DUAL_TIER` reach `U_hard = 59` while failing deep reach (`H2b`)?** Separate reserve churn (`19,733` evictions, `5,045` reconstructions) from core size (`1,500` vs `2,000`) and test a *slow/sticky* deep-reach tier rather than a fast FIFO buffer.
4. **Why did `EARLY` beat `FULL` on strict `d×d` transfer (`H3c`)?** Test whether late W4–W6 entries in `BOUNDED_DL_COMPACT` are over-compressed near `dl <= 11`, and compare against actual end-of-W3 snapshots plus structured (non-uniform) cross-stage composition rules.
5. **Non-degenerate cohesion / credit-based retention (`P2-7`):** replace `live_children` tie-breaks (where zero victims ever had children) with a metric that genuinely differentiates retained entries (e.g., actual reuse/macro-step firings or descendant diversity).
