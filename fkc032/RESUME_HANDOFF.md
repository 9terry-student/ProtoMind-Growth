# FKC-032 reproduction and handoff

Read `AGENTS.md`, `registry/`, `RESULTS.md`, `REVIEW_RECORD.md`, and `EXECUTION_STATE.md`. All earlier phases (`FKC-001` through `FKC-031`) are preserved unmodified.

## Authoritative files, commits, and checksums

- Parent commit (`FKC-031` pushed): `c60d163ba121fb2838e3ffb04beeffc998611869` on `research/protomind-fkc-031-developmental-value`.
- Active research branch (`FKC-032`, local): `research/protomind-fkc-032-functional-organization`.
- Prospective registration commit (`FKC-032`, before code): `5f44df186ed0b4a10c61b56ea870c8549a7ead5b`.
- Frozen implementation commit (`FKC-032`, before confirmatory run): `21dab6be1b63a05f82c9ca4f9ff21b1131bf7dc9` (`code_or_registry_dirty: false`).
- Registration checksums (`fkc032/registry/REGISTRATION_SHA256SUMS`):
  - `1fdbdfab98b90a5ef5504b356f4509f970252caf1e85bbb57fe12fa662db9371  E1_FUNCTIONAL_CLASSES_AND_LINEAGES.json`
  - `b55b59392d83bc646c2ac7e2d482d1ec6b99a859a95d58c345a6002266331e0d  E2_INFORMATIVE_CUMULATIVE_TRANSFER.json`
  - `0de8cf8a22f1beba9d07345f43775f0dbf8f5f4515cad5cb2768a110cc90da56  E3_BOUNDED_RETENTION_AND_ORGANIZATION.json`
- Frozen code checksums (at `21dab6b`, recorded inside `results/summary.json` and `e1.json`):
  - `dfcf9d638ca10170b574fcfd2480538421f4fae72982234ae0a8ecfb2f331c0f  fkc032/sk_core.py`
  - `3ba592641cda5470312e6916421fc076b057255eab6889980806fc921ea0d79b  fkc032/sk_learner.py`
  - `a3b4fea22d26d014f56a289d31f9673192e81feefaf7240300556d0442329678  fkc032/run.py`
  - `b7cc096d64f34a421ade175f4d7cbfb52310f1f0e3a5c3bc8328ecb047f21071  fkc032/verify.py`
  - `f6bfdfc5e545f1873a7005c952b85aafb53c9a3e743cdd0d0ebb1a08ddf146f0  fkc031/sk_core.py`
- Frozen results archive (`fkc032/results/SHA256SUMS`, untracked pending confirmation):
  - `bd2503dad6c80237e951edc3d8f76588c54efff20f4df57ce6d0e38c09a1a9fe  run.zip` (`68,184` bytes; `e1.json` `332,873` B, `e2.json` `51,675` B, `e3.json` `289,032` B)
  - `e84d42bd0c16abf875965b0ebb72aa05b07bf48e02d46889eced9efe42d77b31  summary.json` (`11,774` bytes)

Recorded environment: Windows 11 (`Windows-11-10.0.26300-SP0`), Python `3.13.2`, NumPy `2.5.3` (CPU only, zero gradient, `scale = 1.0`).

## Verify frozen records

From `repo/`:

```text
python -m fkc032.verify
python -m fkc031.verify
python -m fkc030.verify
python -m fkc029.verify
python -m fkc028.verify
python -m pytest fkc002 -q
```

To verify full deterministic replay (~`7 min`):

```text
python -m fkc032.run <scratch_raw> --package <scratch_pkg>
python -m fkc032.verify fkc032/results --replay <scratch_pkg>/run.zip
```

## Non-retroactive preservation rules

- Do **not** modify `fkc032/registry/`, `fkc032/*.py`, or `fkc032/results/` after confirmatory execution.
- Preserve all `10` frozen FKC-032 verdicts (`3` `SUPPORTED`, `7` `NOT_SUPPORTED`, `0` `UNINFORMATIVE`), all `6` P2 disclosures, and all `10` P3 notes verbatim.
- Keep `BOUNDED_DL_COMPACT`'s performance (`U_hard = 52`, `U5_a4 = 132`, `bsk7 = 1,830`, `rel>=6 = 668`, `17/20` classics, `21,073` peak nodes) strictly labeled as an **exploratory finding**, never promoted to a confirmatory verdict.
- Raw scratch output remains in `C:\Users\Home1\.mixdog\data\scratch\s.2f5d0be08c5aeecd\fkc032_confirmatory_out`; blind reviewer probe scripts remain in `C:\Users\Home1\.mixdog\data\scratch\s.03456d1a726c4257\fkc032_probe`.

## Candidate follow-up directions (for prospective FKC-033 design after preservation)

1. **Preregistered confirmatory audit of adaptive capacity-bounded compactness (`BOUNDED_DL_COMPACT`):** test across `K_cap` sweep, literal vs compiled execution, interleaved wall-clock matching, **admitted-only vs generated** discovery accounting (fixing P2-6), and deep-reach (`rel>=8`, `rel>=10`) trade-offs vs rigid `dl` caps and unbounded banks.
2. **Non-degenerate cohesion / usage retention policies:** fix `BOUNDED_BACKBONE`'s P2-5 tie-break degeneracy (e.g., tenure/grace window before eviction eligibility, or anti-bloat lineage pruning motivated by `E1b` `R3`'s `+6` `U_hard` gain).
3. **Disentangling `H2a` Stage-2 transfer beyond 1-step `K`/`S` wrapping:** test derived × derived transfer excluding trivial `(K/S) x late` wrappers (P2-3) and separate high-cost bloat (`E2c` P2-4) from compositional depth.
4. **Controlled lineage knockouts with budget-matched non-overlapping controls:** account for zero-cost skipped-pair budget reallocation and exclude subtree members from the matched control pool (P2-2).
