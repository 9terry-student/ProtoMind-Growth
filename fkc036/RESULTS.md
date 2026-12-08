# FKC-036 Confirmatory Results Record

- **Phase:** `FKC-036` — Standalone `protomind_core` v1.0.0 and 3-Valued Structural Verification
- **Branch:** `research/protomind-fkc-036-autonomous-expansion-core`
- **Parent (`FKC-035` final, untouched):** `83cbeb85bec653955a47a689f8d2f8d0055d8931` (`fkc035/results/run.zip` SHA-256 `3d87019c1ea3f6f0229a51a86d16c52b695065936630e3f3f9e89b1e9d6cf37b`)
- **Prospective registration commit:** `ae55d5067530dba17d7454c24b12a5113221e1a5`
- **Frozen implementation commit:** `e4e2bc552078715b39c04dbb1981912ba2929449` (`code_or_registry_dirty: false`)
- **Confirmatory seeds (`n = 7` fresh primes):** `[36107, 36109, 36131, 36137, 36151, 36161, 36187]` (excluded pilot: `36001`)
- **Compute mode:** `CPU_ONLY_ZERO_GRADIENT` (`308.6973s` total; `fkc036.verify` `32.02s`)
- **Official Verdicts:** **`3 SUPPORTED` (`H1a`, `H1b`, `H3a`) / `3 NOT_SUPPORTED` (`H2a`, `H2b`, `H2c`)** — `35/42` individual criteria passed
- **Independent verifier:** `python -B -u -m fkc036.verify fkc036/results` → **`exit 0` (`PASS CLEAN_EXACT RFC8259_STRICT`)**
- **Blind adversarial review:** **`PASS_WITH_DISCLOSURES`** (`0` CRITICAL, `0` MAJOR, `6` MINOR, `8` DISCLOSURE — see `fkc036/REVIEW_RECORD.md`)

---

## 1. Official Confirmatory Verdict Table (`fkc036/results/summary.json`)

| ID | Study / Hypothesis | Verdict | Passed Criteria | Key 7-Seed Evidence | Failure Reason / Note |
|---|---|---|---|---|---|
| `H1a` | Three-valued verifier soundness & isolation | **SUPPORTED** | `6/6` | `zero_fkc=true`, `verifier` imports `["enum","json"]`, `RawSK_{<=7}` `20,134` trees (`1,261` keys) & `U_ext` (`375` keys × 2) `0` mismatches, `8/8` neg controls `REFUTED`, `2/2` divergence terms NF-`UNRESOLVED`, `2/2` diverging rewrites NF-`UNRESOLVED` + `proved_structural_weak` | All checks pass |
| `H1b` | Separate read-only `FKC-035` M1 re-audit | **SUPPORTED** | `9/9` | `fkc035/results/run.zip` SHA-256 intact, `E1` `1,176/0/0`, `E2` `1,812/0/0`, `E3a` `3,346/0/0` (`ks=0`), `E3c` NF `19 PROVED / 0 REFUTED / 2 UNRESOLVED`, `E3c` structural **`21/21 PROVED`** | Frozen `FKC-035` unmodified (`fkc035.verify` still exits `1` on M1) |
| `H2a` | `CORE_V1_UNIFORM` expansion vs matched `NO_REUSE_LONG` | **NOT_SUPPORTED** | `4/7` | DAG `1,072/0/0`, dangling `0`, ckpt `exact_match=true`, alloc parity `7/7` (max `|Δ|=858 ≤ 2,400`); `u_hard` `[13,7,10,12,14,9,8]` vs `[12,13,7,9,12,13,9]` (`Δ=[1,-6,3,3,2,-4,-1]`, med `1`, `p=0.5469`), untyp `[10,6,7,7,10,5,5]` (`5/7 ≥ 6`) | Failed `Δ ≥ 6`, `p ≤ 0.0156`, and untyp `≥ 6` (`6/7`). By contrast, ablation **`CORE_V1_HINDSIGHT`** reached `[20,17,14,16,15,23,19]` (`7/7` over uniform & no-reuse, `p=0.0078`) |
| `H2b` | `CORE_V1_UNIFORM` selection & sound `d×d` theory | **NOT_SUPPORTED** | `9/10` | `u_hard` vs `RAND_TOOL` `[1,1,0,0,0,0,0]` (`Δ=[12,6,10,12,14,9,8]`, `p=0.0078`); `3,488/3,488` laws `PROVED` (`ks=0`), ground-sub `20,058/0/870`, `non_degen_frac` `[0.967..1.0]` vs `[0.674..0.872]` (`7/7`, `p=0.0078`), `ge2var_nd` `7/7 ≥ 1`, `3var_nd` `7/7 = 1`, **`97/97` structural traces `PROVED` (`2` NF-`UNRESOLVED`, `0` `REFUTED`)**, retention `1.0` (`7/7`) | Missed only `core_minus_rand_tool_u_hard >= 10` (`4/7` passed vs required `6/7`; `3` seeds were `6, 9, 8`) |
| `H2c` | External uniform solver transfer (`200k` allocs) | **NOT_SUPPORTED** | `1/4` | Newly composed `u_hard`: `WITH_CORE_V1_TOOLS` `[4,1,6,3,4,2,2]` vs `WITH_RAND_TOOLS` `[0,0,0,0,0,0,0]` (`p=0.0078`, `4/7 ≥ 3`) vs **`PRIM_ONLY_H15` `[7,6,4,8,6,5,6]`** (`Δ=[-3,-5,2,-5,-2,-3,-4]`, `p=0.9922`) | Beat random tools `7/7` (below `≥ 3` threshold on 3 seeds), but **lost to nontrivial `PRIM_ONLY_H15` on `6/7` seeds** |
| `H3a` | Independent `IPC(→)` reference (`strict_mg_beyond_raw7`) | **SUPPORTED** | `6/6` | `588/588` lemmas `PROVED`, neg control `REFUTED`; `HINDSIGHT_HIGH` `[336..895]` (`Δ=[330..880]`, `p=0.0078`) & `UNIFORM_HIGH` `[100..465]` (`Δ=[84..456]`, `p=0.0078`) vs `NO_REUSE_LONG` `[6..20]` | Strict non-subsumption eliminates `FKC-035` Disclosure #1; zero fusion with `E2` |

*Wilcoxon exact one-sided threshold for `n = 7`: `p ≤ 0.015625` (minimum attainable `p = 1/128 = 0.0078125`). All 12 reported p-values were independently verified by `fkc036/verify.py` (integer DP) and by the blind reviewer (brute-force sign enumeration).*

---

## 2. E1 — Three-Valued Verifier & Read-Only `FKC-035` Re-Audit

### 2.1 Isolation, Equivalence, and Control Battery (`H1a`)
- **AST Isolation:** Zero `fkc*` imports and zero dynamic imports across `protomind_core/{__init__,__main__,sk_engine,verifier,core}.py`. `protomind_core/verifier.py` imports **only** Python stdlib `enum` and `json`.
- **Engine Equivalence (`protomind_core.sk_engine.eval_demand` vs `fkc031.sk_core.eval_demand`):**
  - All `20,134` binary `{K, S}` trees with `1..7` leaves checked: exact `9`-tuple match, **`0` mismatches**, yielding the exact `1,261`-key `RawSK_{<=7}` panel set.
  - All `375` `U_ext` canonical keys checked twice (open canonical body with `base_level=arity` and standard `{S, K}` bracket-abstracted term): **`0` mismatches**.
- **Executable Control Battery:**
  - `8/8` negative controls returned **`REFUTED`** (`corrupted_ipc_lemma_via_verify_ipc_lemma_library`, `corrupted_db_open_law_non_equal_rhs`, `corrupted_rewrite_wrong_context_path`, `corrupted_rewrite_nonlinear_var_mismatch`, `corrupted_rewrite_forged_unverified_law_id`, `corrupted_rewrite_wrong_rhs_replacement`, `corrupted_rewrite_unbound_fresh_rhs_var`, `corrupted_dag_dangling_or_cyclic_parent`).
  - `2/2` divergence boundary terms returned **`UNRESOLVED`** under NF (`omega_self_application`, `m_applied_to_triple_self_applicator`).
  - `2/2` diverging contextual rewrites returned NF **`UNRESOLVED`** (`lhs_db_steps`) **and** structural **`PROVED` (`proved_structural_weak`)** (`M_T_omega_to_M_omega`, `T_omega_Kx0_to_Kx0_omega`).

### 2.2 Separate Read-Only `FKC-035` Re-Audit (`H1b`)
- `fkc035/results/run.zip` SHA-256 verified before and after: `3d87019c1ea3f6f0229a51a86d16c52b695065936630e3f3f9e89b1e9d6cf37b` (unmodified).
- **`E1` lemmas:** `1,176` `PROVED`, `0` `REFUTED`, `0` `UNRESOLVED`.
- **`E2` DAG nodes:** `1,812` `PROVED`, `0` `REFUTED`, `0` `UNRESOLVED`.
- **`E3a` strict `d×d` laws:** `3,346` `PROVED`, `0` `REFUTED`, `0` `UNRESOLVED`, `0` primitive `K`/`S` violations.
- **`E3c` simplified pairs (`21` total):** NF = `19 PROVED / 0 REFUTED / 2 UNRESOLVED`; structural contextual witness = **`21/21 PROVED` (`0` `REFUTED`, `0` `UNRESOLVED`)**.
- **Exact witnesses for the 2 `FKC-035` `M1` timeout pairs:**

| Seed | Pair # | Expression Rewrite (`orig -> rewritten`) | NF Status (Reason) | Structural Status & Witness |
|---|---|---|---|---|
| `35111` | `1` | `[[8, [10, 11]], ["V", 0]] -> [[8, 11], ["V", 0]]` | `UNRESOLVED` (`lhs_recursion_limit`; `lhs_db_steps` at 100k steps in reviewer probe) | `PROVED` (`proved_structural_weak`): `law_idx=14`, `path=[0]`, `subst={"0": 11}` |
| `35153` | `3` | `[[[10, 20], [4, 1]], [["V", 1], 1]] -> [[[4, 1], 20], [["V", 1], 1]]` | `UNRESOLVED` (`lhs_recursion_limit`; `lhs_db_steps` at 100k steps in reviewer probe) | `PROVED` (`proved_structural_weak`): `law_idx=68`, `path=[0]`, `subst={"0": 20, "1": 1}` |

*This separate re-audit preserves `FKC-035`'s original frozen archive and does not alter `fkc035.verify` (which still returns `exit 1`).*

---

## 3. E2 — Standalone `protomind_core` v1.0.0 in Pure `{S, K}`

### 3.1 Four-Arm Matched-Allocation Comparison (`600k` target, zero episode cap)

Every one of the `28` E2 runs (`4` arms × `7` seeds) terminated strictly within `598,802–599,873` `exec_allocs` (total spread `1,071`, well inside `alloc_parity_tolerance = 2,400`). In Period 1 (`{K, S}` only, `horizon = 9`), all 3 tool-expanding arms saturated the cache at `2,218–2,239` allocs (`20,000` consecutive cached episodes) and rolled the remaining `~72.8k` allocs forward into Periods 2–8; zero cache saturation occurred in Periods 2–8 or in `NO_REUSE_LONG_MATCHED`.

| Arm | `exec_allocs` Range | Unique Evals | Episodes | Stack Steps | Bank Size | `beyond_SK7` (med) | `u_hard` (7 seeds, med) | Untypable `u_hard` | `u5_a3` | Derived-Med. Frac | Core Wall/Seed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `CORE_V1_UNIFORM` | `599,031–599,660` | `4,528–5,781` | `29.8k–34.7k` | `266k–310k` | `1,916–2,518` | `730–1,044` (`977`) | `[13,7,10,12,14,9,8]` (`10`) | `[10,6,7,7,10,5,5]` | `8–16` | `0.938–0.953` | `0.95–1.10s` |
| `CORE_V1_HINDSIGHT` *(ablation)* | `598,811–599,211` | `6,112–7,216` | `28.2k–34.0k` | `252k–304k` | `2,328–2,625` | `1,192–1,423` (`1,345`) | **`[20,17,14,16,15,23,19]` (`17`)** | **`[14,10,10,10,9,16,12]`** | `16–24` | `0.949–0.955` | `3.25–3.83s` |
| `NO_REUSE_LONG_MATCHED` | `598,802–599,719` | `18,421–18,822` | `324k–345k` | `5.49M–5.84M` | `8,561–8,730` | `6,028–6,207` (`6,130`) | `[12,13,7,9,12,13,9]` (`12`) | `[8,9,6,7,9,9,5]` | `26–30` | `0.000` | `6.91–7.66s` |
| `RAND_TOOL_MATCHED` | `598,812–599,873` | `2,539–3,947` | `27.6k–34.2k` | `247k–307k` | `1,036–1,620` | `311–565` (`404`) | `[1,1,0,0,0,0,0]` (`0`) | `[1,1,0,0,0,0,0]` | `5–8` | `0.886–0.927` | `1.05–1.82s` |

- **Per-period median `u_hard` (`P1..P8`):**
  - `CORE_V1_UNIFORM`: `[0, 3, 5, 5, 7, 8, 10, 10]` (slow growth after P2; plateaus at P7–P8)
  - `CORE_V1_HINDSIGHT`: `[0, 9, 10, 13, 14, 15, 16, 17]` (immediate jump to `9` at P2, steady growth through P8)
  - `NO_REUSE_LONG_MATCHED`: `[0, 1, 3, 5, 7, 8, 10, 12]` (still climbing at P8, but requires `~19×` more stack steps and `~2×` wall time vs hindsight)
  - `RAND_TOOL_MATCHED`: `[0, 0, 0, 0, 0, 0, 0, 0]`
- **Alternative constructions** (duplicate `(fi, ai)` pairs hitting known canonical IDs): `CORE_V1_UNIFORM` `2,106–2,831`; `CORE_V1_HINDSIGHT` `3,319–4,142`; `NO_REUSE_LONG_MATCHED` `9,531–9,775`; `RAND_TOOL_MATCHED` `648–1,941`.
- **Max reuse depth / primitive leaves:** `CORE_V1_UNIFORM` `1–3` / `13–21`; `CORE_V1_HINDSIGHT` `2` / `14–21`; `RAND_TOOL_MATCHED` `1–2` / `17–29`.

### 3.2 Key Scientific Discovery: Hindsight Policy Under Uncapped Allocation Budgets *(Post-Hoc / Registered Ablation)*

In `FKC-035` (`H2c`), hindsight failed significance against uniform (`p = 0.0625`, `5/7` seeds) under the `2,500` episode/generation cap, motivating our choice of `policy_mode="uniform"` as the `FKC-036` Core v1 default. Removing the episode cap reversed that conclusion across all 7 fresh seeds:

| Paired Comparison (`u_hard`, observational) | Per-Seed `Δ` (`[36107..36187]`) | Median `Δ` | Seeds `> 0` | Exact One-Sided Wilcoxon `p` |
|---|---|---|---|---|
| `CORE_V1_HINDSIGHT − CORE_V1_UNIFORM` | `[+7, +10, +4, +4, +1, +14, +11]` | **`+7`** | **`7/7`** | **`0.0078125`** |
| `CORE_V1_HINDSIGHT − NO_REUSE_LONG_MATCHED` | `[+8, +4, +7, +7, +3, +10, +10]` | **`+7`** | **`7/7`** | **`0.0078125`** |
| `CORE_V1_HINDSIGHT − RAND_TOOL_MATCHED` | `[+19, +16, +14, +16, +15, +23, +19]` | **`+16`** | **`7/7`** | **`0.0078125`** |

*Mechanism evidence:* At identical `~599k` `exec_allocs` and similar episode counts (`~31k`), `CORE_V1_HINDSIGHT` executed **`6,112–7,216`** unique evaluations versus **`4,528–5,781`** for `CORE_V1_UNIFORM` (`~89` vs `~113` allocs/eval, `+26%` throughput), steering compositions away from expensive/diverging reductions toward compact normalizing combinators even while P8 exact-goal reprovability was near zero (`0.0–0.0018`). Wall-time overhead was `3.58×` vs uniform (`3.56s` vs `0.99s`/seed), yet still `~2×` faster than `NO_REUSE_LONG_MATCHED` (`7.21s`/seed). **This finding is strictly observational; it does not alter the official `NOT_SUPPORTED` verdict of `H2a` (which registered `CORE_V1_UNIFORM`).**

### 3.3 Strict `derived × derived` Equational Laws & Full-Bank Ground Substitution (`H2b`)

- **`CORE_V1_UNIFORM` (`28` tools/seed):** `T_full = [81,92,52,78,93,85,96]`, `T_min = [79,87,50,76,91,83,91]` (sum `557`). Non-degenerate (`all_vars_retained`): **`551/557` (`98.9%`, only `6` var-dropping)**; per-seed fraction `[1.0, 1.0, 1.0, 1.0, 0.967033, 1.0, 0.967033]`. Multi-variable non-degenerate: `ge2var_nd = [20,20,1,20,20,1,20]`, `3var_nd = [1,1,1,1,1,1,1]` (**exact `B`-associativity `((B ((B x0) x1)) x2) -> ((B x0) ((B x1) x2))` on all `7/7` seeds**, e.g. seed `36107` `L5 = [3, [0, [1, 2]]]`). Weak vs extensional: `weak_beta = [41,50,13,41,59,33,63]`, `extensional_beta_eta = [38,37,37,35,32,50,28]`, `weak_unresolved = 0`. Separate `theory_allocs`: `100,891–219,251`.
- **`RAND_TOOL_MATCHED` (`28` tools/seed):** `T_full = [377..651]`, `T_min = [353,510,399,454,579,282,354]` (sum `2,931`). Non-degenerate: `2,149/2,931` (`73.3%`, `782` var-dropping); per-seed fraction `[0.790368, 0.752941, 0.751880, 0.682819, 0.673575, 0.872340, 0.677966]`. Separate `theory_allocs`: `306,340–821,538`.
- **Independent verification:** `3,488/3,488` `T_min` laws `PROVED` (`0` `REFUTED`, `0` `UNRESOLVED`, `0` primitive `K`/`S` atoms).
- **Full-bank ground substitution** (`6` random substitutions per law drawn from **all** canonical bank IDs including intermediate sub-applications, `bank_size = 1,916–2,518` for core, `1,036–1,620` for rand):
  - `CORE_V1_UNIFORM`: `2,789` `PROVED`, **`0` `REFUTED`**, `553` `UNRESOLVED` (`3,342` samples).
  - `RAND_TOOL_MATCHED`: `17,269` `PROVED`, **`0` `REFUTED`**, `317` `UNRESOLVED` (`17,586` samples).
  - Combined: **`20,058` `PROVED`, `0` `REFUTED`, `870` `UNRESOLVED`**.
- **Observational law trajectory (`CORE_V1_UNIFORM`, seed `36107` example):** `P2` (`14` tools) `T_min=9` (`ge2_nd=1`, `3v_nd=1`) → `P4` (`22` tools) `T_min=53` (`ge2_nd=20`) → `P6` (`26` tools) `T_min=65` → `P8` (`28` tools) `T_min=79`.
- **Shuffled-RHS control (`CORE_V1_UNIFORM`):** `1–3` coincidental valid equations proved per seed out of `52–96` shuffled pairs (`0–1` random-corpus simplifications; `0` observed-corpus simplifications).

### 3.4 Contextual `RewriteTrace` Simplification — Live Validation of 3-Valued Verification
- **Random corpus (`250`/seed, `1,750` total):** `T_min = T_full = [7,7,1,7,8,5,7]` (`42` simplified, retention `1.0` `7/7`; shuffled `[0,1,0,1,1,0,1]`).
- **Agent-observed corpus (`250`/seed, `1,750` total):** `T_min = T_full = [6,10,4,8,14,6,7]` (`55` simplified, retention `1.0` `7/7`; shuffled `[0,0,0,0,0,0,0]`).
- **Live 3-valued separation (`97` total simplified expressions):**
  - Structural `RewriteTrace`: **`97/97 PROVED`** (`0` `REFUTED`, `0` `UNRESOLVED`).
  - Normal-form check: `95 PROVED / 0 REFUTED / 2 UNRESOLVED`.
  - Both live `NF-UNRESOLVED` expressions occurred in seed `36161` (`random_corpus`):
    1. `[[[1,22],["V",0]],[9,[8,16]]] -> [[[1,22],["V",0]],[17,16]]` (`law_idx=20`, `path=[1]`, `subst={"0":16}`, saves `2` nodes): NF=`UNRESOLVED` (`lhs_db_steps`), structural=`PROVED` (`proved_structural_beta_eta`).
    2. `[[["V",1],[["V",0],[23,[27,10]]]],26] -> [[["V",1],[["V",0],[17,10]]],26]` (`law_idx=43`, `path=[0,1,1]`, `subst={"0":10}`, saves `2` nodes): NF=`UNRESOLVED` (`lhs_recursion_limit`), structural=`PROVED` (`proved_structural_beta_eta`).
  - An `FKC-035`-style NF-only verifier would have suffered a repeat of `M1` on these 2 fresh pairs.

### 3.5 External Naive Uniform Solver Transfer (`200k` allocs, `H2c`)

All `28` runs stopped on `alloc_cap` (`198,811–199,940` allocs).

| Condition | Horizon | Newly Composed `u_hard` (7 seeds) | Total `u_hard` (incl. supplied) | Newly Composed `beyond_SK7` |
|---|---|---|---|---|
| `WITH_CORE_V1_TOOLS` | `7` | `[4, 1, 6, 3, 4, 2, 2]` (med `3`) | `[5, 2, 7, 4, 5, 4, 3]` (`1–2` supplied) | `176–346` |
| `WITH_RAND_TOOLS` | `7` | `[0, 0, 0, 0, 0, 0, 0]` (`0`) | `[0, 0, 0, 0, 0, 0, 0]` | `45–105` |
| `PRIM_ONLY_H15` | `15` | **`[7, 6, 4, 8, 6, 5, 6]` (med `6`)** | `[7, 6, 4, 8, 6, 5, 6]` | `2,223–2,310` |
| `PRIM_ONLY_H17_DIAG` | `17` | `[3, 2, 2, 3, 4, 4, 4]` (med `3`) | `[3, 2, 2, 3, 4, 4, 4]` | `2,168–2,290` |

### 3.6 Checkpoint Round-Trip Determinism
- Seed `36107`, `CORE_V1_UNIFORM`, split after Period `4`, serialized via strict JSON (`326,020` B clock-stripped state, SHA-256 `9881101c2d924d5c573c005ba3413f81f32029de3b64721c83f6e62aea982d81`), reloaded via `ProtoMindCore.from_checkpoint`, continued through Period `8`.
- **`10/10` exact-match checks `true`** (including `matches_main_e2_run: true`).

---

## 4. E3 — Independent `IPC(→)` Reference (`H3a`, Zero Fusion with E2)

| Arm | Horizon | `strict_mg_beyond_raw7` (7 seeds, med) | Naive `mg_beyond_raw7` | Stack Steps | Mean Reprov | `ipc_bench_ns` Subsumed | Lemmas Verified |
|---|---|---|---|---|---|---|---|
| `IPC_HINDSIGHT_HIGH_REPROV` | `9` | **`[336, 529, 542, 895, 421, 229, 697]` (`529`)** | `[368..911]` | `74,424–80,389` | `0.0153–0.0214` | `2–48` | `196/196` |
| `IPC_HINDSIGHT_LOW_REPROV` | `9` | `[317, 381, 455, 430, 209, 280, 493]` (`381`) | `[322..495]` | `72,921–76,200` | `0.0169–0.0212` | `1–25` | `196/196` |
| `IPC_UNIFORM_HIGH_REPROV` | `9` | `[370, 465, 122, 317, 108, 465, 100]` (`317`) | `[104..510]` | `64,680–75,804` | `0.0081–0.0116` | `0–45` | `196/196` |
| `IPC_NO_REUSE_LONG` | `19` | `[6, 12, 20, 15, 12, 9, 16]` (`12`) | `[9..22]` | `74,173–74,819` | `0.0135–0.0158` | `0–6` | `—` |

- **Secondary diagnostics (fresh seeds):**
  - `HIGH_REPROV − LOW_REPROV`: `Δ = [+19, +148, +87, +465, +212, -51, +204]` (`6/7` positive, `p = 0.0234375`) — **replicates the `FKC-035` `H1c` inversion** against the low-reprovability heuristic.
  - `HINDSIGHT − UNIFORM` (both `HIGH_REPROV`): `Δ = [-34, +64, +420, +578, +313, -236, +597]` (`5/7` positive, `p = 0.0546875`).
- All `588/588` extracted lemmas (`28 × 3 × 7`) had primitive RPN expansions (`≤ 2,048` tokens) and independently replayed to `PROVED`.

---

## 5. Provenance Classification

- **`HUMAN_SPECIFIED_PRIOR`:** `{K, S}`, binary application, demand-driven normal-order `λβη` reduction (`sk_engine.py`), compiled DAG dependency tracker, uniform stack explorer + optional hindsight backoff table, intrinsic `compact_rel` selector (`dl`, all outer args used), `d×d` law templates (`1var`, `2var`, `3var`), lossless backward subsumption, and 3-valued/structural verifier rules (`verifier.py`).
- **`PROTOMIND_CORE_GENERATED`:** Self-generated stack rollouts, novel canonical combinators (`1,916–2,625` bank nodes), alternative constructions, `1,072` verified promoted-tool DAG nodes, `3,488` verified strict `d×d` `T_min` laws (including `B`-associativity on `7/7` seeds), and `97` explicit contextual `RewriteTrace` proofs.
- **`EVALUATOR_ONLY` (read strictly post-hoc in `fkc036/run.py`, never exposed to `protomind_core`):** `U_core` (`267`), `U_ext` (`375`), `RawSK_{<=7}` (`1,261`), `U_hard` (`350`: `230` typable / `120` untypable), `U5_a3` (`2,459`), `RawIPC_{<=7}` (`893`, `385` most-general), `IPC_HARD_NS` (`203`), `IPC_BENCH_NS` (`662`).

---

## 6. Candid Interpretation & Implications for `FKC-037` / `protomind_core` v1.1

1. **Verification architecture succeeded (`H1a`, `H1b`):** Moving from 2-valued NF-only checking to 3-valued semantic + structural contextual `RewriteTrace` checking resolved `FKC-035` `M1` cleanly in a separate read-only re-audit (`21/21` `PROVED`) **and** prevented a repeat failure on `2` live diverging expressions in `FKC-036` (`97/97` `PROVED`, `0` `MAJOR` findings).
2. **Removing hindsight from Core v1 was refuted under uncapped budgets (`H2a`):** With strict `600k` alloc parity (`M2` eliminated), pure uniform exploration with `28` tools no longer beats `NO_REUSE_LONG_MATCHED` (`med 10 vs 12`, `p = 0.547`), whereas hindsight beats both uniform (`+7`, `7/7`, `p = 0.0078`) and no-reuse (`+7`, `7/7`, `p = 0.0078`) by raising unique normalizing evaluations per alloc by `+26%`. Core v1.1 should prospectively test hindsight (and simpler termination-avoiding / yield-aware explorers) as the default policy.
3. **Naive short-horizon random solver transfer loses to `PRIM_ONLY_H15` (`H2c`):** With a `30`-action space (`K, S + 28` tools) at `horizon = 7`, uniform random sampling suffers action-space dilution and discovers fewer newly composed `u_hard` combinators (`med 3`) than raw `{K, S}` at `horizon = 15` (`med 6`, `6/7` seeds). Useful external transfer requires either a smaller/higher-leverage tool subset or a guided transfer policy rather than dumping all `28` tools into a naive uniform sampler.
4. **Hardening items from blind review (`MINOR 1–6`):** Independently re-verify law `weak_class` tags via `classify_law_weak_vs_ext`, optionally re-verify law equations inside `verify_rewrite_trace`, separate cycle vs dangling assertions in control 8, reject float path bits (`isinstance(bit, bool) or not isinstance(bit, int)`), extend engine equivalence to derived-tool rules, and decouple `verifier.py` import from `protomind_core/__init__.py`.
