# FKC-037 Resume Handoff (for FKC-038+)

* **Current finalized phase:** **FKC-037** (`protomind_core` **v1.1.0**, pure `{S, K}` combinatory logic, `CPU_ONLY_ZERO_GRADIENT`)
* **Branch:** `research/protomind-fkc-037-core-v1-1-expansion`
* **Key commits:** parent FKC-036 `a6c08666b40d57b974149c9fc6357300bc20cb90` → FKC-037 registration `45019c4135a045ae20cedec99a34e5f19195d5a9` → FKC-037 frozen code `0bd9399ed7a2ad1c5cdaec1d7d6d1c99013063fa` → FKC-037 final preservation commit (git `HEAD` on branch)
* **Standing verdict:** **5 SUPPORTED / 3 NOT_SUPPORTED** (`H1a, H1b, H2c, H3a, H4a` SUPPORTED; `H2a, H2b, H4b` NOT_SUPPORTED); blind review **`PASS_WITH_DISCLOSURES`** (`0 CRIT / 0 MAJ / 8 MIN / 8 DISC`).

## Established Scientific Facts Entering FKC-038

1. **Goal-free normalization survival + cross-period retention is the canonical Core learning baseline.** Goal-conditioning (`HINDSIGHT`) adds **no** `u_hard` benefit over matched `SURVIVAL` (`H2b = NOT_SUPPORTED`: med `-1` both reset and retained at 8p, `-2` at 16p) while costing `3.4–5.0×` policy wall time and `4.0–5.0×` checkpoint bytes. Cross-period table retention (`decay=0.5`, `H2c = SUPPORTED`) drives the large jump (`SURVIVAL`: `25 → 34` `u_hard` at 8p, `40` at 16p).
2. **Late-stage `u_hard` plateau under fixed tool schedule:** After tool promotion stops at P12, `EXT16_SURVIVAL_RETAIN` plateaus at `u_hard` med `40` (P14–P16) even while `beyond_SK7` grows steadily (`~267`/period, reaching `5,043`).
3. **Genuine structural corpus divergence:** Compact-relevant tool libraries occupy a nearly disjoint region from long-horizon primitive search (`beyond_SK7` Jaccard `0.0487`), enriched `5–8×` in linear/BCI combinators and populated by non-panel high-reuse hubs (e.g., `eid=1688`, `eid=2463`).
4. **Online verified-law feedback is sound (`H4a = SUPPORTED`, `734/734` traces) but batch discovery does not break even in 8 periods (`H4b = NOT_SUPPORTED`, ROI `0.031–0.096`).** Future law utilization must amortize discovery across much longer lifetimes, discover laws incrementally from already-observed collisions (`alternative_constructions`), or use laws for *structural construction / cross-library compression* rather than raw `eval_demand` caching alone.
5. **External solver transfer (`E4b`, observational):** Naive uniform sampling over 28 tools loses to primitives (`5` vs `6`) due to `allocs/eval` dilution (`112.3` vs `25.0`), whereas compact min-DL subsets recover (`7`) and a **fresh** survival solver over all 28 tools achieves `9` (`7/7` > `PRIM_ONLY_H15_UNIFORM`, `p = 0.0078125`).

## Pending Hardening Items for FKC-038 (`m1`–`m8` from blind review)

1. `m1`: Require `lemma_db` unconditionally in `infer_single_step_witness` (`verifier.py:951`) so no exported function trusts caller `"status"` tags.
2. `m2`: Reject extra unused keys in `verify_rewrite_trace` substitution maps (`verifier.py:871-872`).
3. `m3`: Propagate parent `UNRESOLVED` to child `UNRESOLVED` instead of `INVALID_EVIDENCE` (`verifier.py:487-488`).
4. `m4`: Distinguish IPC non-principal instance from false theorem (`verifier.py:239`).
5. `m5`: Surface DAG `refuted`/`invalid` lists directly in ground-sub audit counters (`run.py:829,846`).
6. `m6`: Live-recompute engine equivalence, checkpoint parity, and ground-sub counts in `verify.py`.
7. `m7`: Fix de Bruijn level inner-lambda binder naming in `_format_canon_lambda` and `_bracket_abs` (`run.py:226,347`).
8. `m8`: Key private law caches by law-list identity/digest, not integer index alone (`verifier.py:848`).

## Open Research Directions (Pure `{S, K}` — No Heterogeneous Fusion Yet)

* **Zero-extra-alloc incremental law extraction:** Mine equational identities directly from the Core's existing `alternative_constructions` collisions (`~56%` of unique evals!) to eliminate the `~48k theory_allocs` bottleneck found in `H4b`.
* **Breaking the P14–P16 plateau:** Investigate ongoing/adaptive tool promotion (or tool retirement/consolidation without forgetting DAG ancestors) beyond 36 tools, higher-depth compositional hierarchies (`mean_reuse_depth` is currently `1.03`), and longer lifetimes (e.g., 32+ periods via checkpoint continuation).
* **Matched-horizon transfer confirmatory test:** Cleanly isolate `policy` (`uniform` vs fresh `survival`) at matched horizon `H=9` (resolving `D8`).
* **Full cost accounting:** Charge `_stack_sig` and decay sweeps inside `cost_ledger` (`D3`) and verifier normalization inside theory cost (`D2`).

## Reproduction & Verification Commands

* Verify frozen FKC-037: `python -B -m fkc037.verify --pkg fkc037/results` (cwd: `repo`)
* Verify frozen FKC-036: extract `a6c08666b40d57b974149c9fc6357300bc20cb90` via `git archive` (required because v1.1.0 upgraded verifier tuple arity from 3 to 4; see `D6`) and run `python -B -m fkc036.verify`.
* Operational rules: do **not** use the `terminal` tool on this Windows host (hangs); avoid PowerShell metacharacters (`;`, `|`, `$`, `@'`); use single `python -B -u script.py` runs.
* Prior-phase preservation: never modify `fkc001`–`fkc037` or their locked registries/results.
