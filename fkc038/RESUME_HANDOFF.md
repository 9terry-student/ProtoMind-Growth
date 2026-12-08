# FKC-038 Resume & Handoff Guide

* **Status:** **FKC-038 FINALIZED** (ready to branch FKC-039 once directed by user)
* **Branch:** `research/protomind-fkc-038-endogenous-knowledge`
* **Frozen Code Commit:** `b41fd4da44f59702ff5630636f0c367e3087b98b`
* **Official Package:** `fkc038/results/{run.zip,summary.json,SHA256SUMS}` (`run.zip` `980e58bf…efd8`, `summary.json` `6e1570f1…bb34`)
* **Preservation Targets:**
  * GitHub remote `origin` (`research/protomind-fkc-038-endogenous-knowledge`)
  * Local Drive mirror: `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_038_<short_sha>` (includes verified git bundle `16fb0ac..<final_sha>`)
  * Google Drive API checksum file: `FKC-038_FINAL_<short_sha>_SHA256SUMS.txt` (`qazwdx2929@gmail.com`)

## Reproduction & Verification Commands

Run inside `repo/` (avoid PowerShell metacharacters; never use the `terminal` tool):

```powershell
# Verify preserved FKC-038 confirmatory package (strict mode, ~69 s)
python -B -u -m fkc038.verify --pkg fkc038/results

# Re-run standalone Core v1.2.0 CLI without any fkc* modules
python -B -u -m protomind_core --periods 4 --allocs-per-period 50000 --online-law-feedback --law-source endogenous

# Verify prior FKC-037 & FKC-036 packages from immutable detached snapshots
git archive --format=zip --output=snap_16fb0ac.zip 16fb0ac0e3844e498e6f6345498c3d0fe6e8fd78
git archive --format=zip --output=snap_a6c0866.zip a6c08666b40d57b974149c9fc6357300bc20cb90
```

## Key Established Facts Entering FKC-039

1. **Pure `{S, K}` endogenous knowledge works at `sk_eval_allocs = 0` — with real verifier/wall costs:** At P16 (`SURVIVAL_RETAIN`), `9,341` unique pure-tool ground equations (`193` direct mult-table entries) yield `238` minimal universal laws (`209` outside the 6 fixed batch templates and not subsumed within 6 steps), including template-free defining rules for `T`, `O`, and Church `2` (`C2`). Cost is `~465k` verifier `db_ops` and `~2.31 s` wall clock (`~15×` batch wall time).
2. **Finite ground support ≠ universal validity:** Even `sup >= 5` collision conjectures are refuted `63.6%` (`SURVIVAL_RETAIN`) / `86.4%` (`UNIFORM`) of the time (`74.3%` / `88.4%` across all `sup >= 2`). Formal open-term verification is non-negotiable.
3. **32-period expansion continues without stalling:** FKC-037's P14–P16 `u_hard` plateau was temporary (`35 → 44`, `+9`, `p = 1/128`; `beyond_SK7` `5,073 → 9,299`, `+3,958`, `p = 1/128`). Continued tool promotion (`CONT68`) deepens reuse (`1.22` vs `1.03`, `p = 1/128`) without `ape` dilution, but does not reliably increase late `beyond_SK7` or `u_hard` (`H3b` NOT_SUPPORTED). `H = 11` hurts `u_hard` (`-10`, `7/7`).
4. **Online endogenous law feedback saves `2.4×` more `eval_demand` calls than batch (`493` vs `207`) at `theory_allocs = 0`, but gives no `u_hard` gain (`H4b` NOT_SUPPORTED) and costs `+61%` wall time (`D2`, `D3`).**
5. **Matched-horizon transfer (`H4c` SUPPORTED):** At both `H = 9` (`+3`, `p = 1/128`) and `H = 7` (`+8`, `p = 1/128`), a fresh survival solver significantly beats uniform using Core's frozen P8 tool library, resolving FKC-037 `D8`.
6. **Immutability:** Never modify `fkc001/`–`fkc038/` or locked registries.

## Recommended FKC-039 Research & Engineering Candidates (Not Yet Authorized)

1. **Remediate `m-A`, `m-B`, `m-C`, and `D1`/`D2`:**
   * Measure `sk_eval_allocs` via delta counter (`m-A`).
   * Make `verify.py` fully standalone on verdict evaluation and archive E4b discovered keys (`m-B`).
   * Close all three `verifier.py` cache boundary gaps (`m-C`).
   * Forward configurable `max_depth` (e.g. `512`) in `verify_sk_dag_nodes` to avoid spurious `normalize_db_depth` at P32+ (`D1`), and itemize batch `discover_laws` verifier `db_ops` (`D2`).
2. **Make endogenous extraction incremental & multi-variable richer:**
   * Replace full P4/P8/P12/P16 re-extraction with incremental delta-collision extraction to cut `endo_form_wall_sec` (`1.65–2.44 s`) below `BASE` overhead (`D2`, `D3`).
   * Address `D4` (`95–98%` 1-variable laws): explore higher-order / multi-variable anti-unification & compositional law chaining (`Tier 2b` defining equations driving algebraic simplification / canonicalization rather than just cache-saving rewrites).
3. **Wall-clock / unified-compute-matched online law utilization:** Test whether **incremental** endogenous laws improve actual discovery under **both** allocation-matched **and** wall-clock-matched budgets, or whether law-guided **action selection / deduplication / backward synthesis** turns saved evals into genuine `u_hard` and `beyond_SK7` gains.
4. **Deeper pure-`{S,K}` or authorized next milestone:** Await user decision on continuing pure `{S, K}` (e.g., 64-period growth, algebraic theory compression, law-guided synthesis) vs any newly authorized direction.
