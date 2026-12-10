# FKC-044 Official Experimental Results — Coherent Knowledge Construction and Revision

- **Phase:** `FKC-044` (`protomind_core` **v1.8.0**, pure untyped `{S, K}` combinatory logic, zero heterogeneous fusion)
- **Branch:** `research/protomind-fkc-044-construction-revision-interaction`
- **Parent Phase (FKC-043, preserved immutably):** `6a45e11dd0b381bdaa44145455f5c3be7504f84b` (Core v1.7.0)
- **Registration Lock and Code of the Official Run:** `5776b2136dea572095356bee6401ab65fdba8ab7` (`registration_locked: true`, `code_or_registry_dirty: false`, `dirty_files: []`; `PROTOCOL.json` `181615507c0fc00f…`, `HYPOTHESES.json` `3d5236241bbf0718…`)
- **Compute Mode & Environment:** `CPU_ONLY_ZERO_GRADIENT`, Python `3.13.2`, Windows 11, 7 single-threaded worker processes, scale `1.0`, `0` gradient calls, `0` GPU use
- **Confirmatory Seeds (`n = 7`):** `[44101, 44111, 44119, 44123, 44129, 44131, 44159]` | E1 fixture seed `44029` | pilot seeds `[44017, 44021, 44027]` (excluded)
- **Schedule:** 24 periods of 75,000 allocations; refresh every 4 periods (6 cycles, P4–P24); E2 freeze at P20
- **Verdicts by registered kind (`HYPOTHESES.json` `tally_policy`):**
  - INTEGRITY: `H1` **SUPPORTED**
  - MECHANISM_CHECK: `H2` **SUPPORTED**
  - EMPIRICAL: `H3` **SUPPORTED**, `H4` **NOT_SUPPORTED**, `H5` **SUPPORTED** (**2 of 3**)
  - Coded total `4 SUPPORTED / 1 NOT_SUPPORTED`. Only the EMPIRICAL verdicts bear on the research question.
- **FKC-043 tallies, for reference (different hypotheses, not comparable):** strict registered text `6/4`, frozen `1f17b55` evaluator `8/2`, archived coded criteria `9/1`.
- **Confirmatory Run:** a single attempt (no cancellation, retry or seed replacement), run wall `351.107 s`. E1 took `46.26 s`; per-seed E2+E3 process wall summed to `1,495.16 s`, giving `1,541.42` process-seconds against the registered `86,400` ceiling. Process-seconds are the summed elapsed time of single-threaded processes, the registered budget unit, not metered CPU time.
- **Independent Verifier (`fkc044/verify.py --require-clean --workers 7`):** `PASS`, 576,392 checks, 0 failed, provenance drift 0, `279.81 s`. The recomputed verdicts are identical to the runner's.
- **Historical Integrity:** `git diff 6a45e11 5776b21 -- fkc001 … fkc043` is empty. During this phase the historical regressions `fkc036`–`fkc043` passed 8/8 on `6a45e11` exports.
- **Blind Review (`fkc044-blind-review`):** recorded verdicts **scientifically supportable** under the locked criteria (`0 CRITICAL / 4 MAJOR / 2 MINOR`, all MAJOR findings interpretive). The defensible result is a trade-off, not unqualified preservation (§8, `REVIEW_RECORD.md` §3).
- **Archived Outputs (`fkc044/results/`):**

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `e1_fixture.zip` | 69,629 | `8e24850c6696559068b4c74d05c07513d34411e0ab4b1f9bff91985c2576153c` |
| `seed_44101.zip` | 2,895,142 | `952c3976f2fff42737f3939d9a36de7a4bece0190b9721184c3788f5b964ace8` |
| `seed_44111.zip` | 3,607,707 | `4b3c9e22bafd5d7314e088eb239461d4234048e4c10a7d329cdc2e2bd3dc7599` |
| `seed_44119.zip` | 3,917,483 | `92b7e36f1ea8d3dfb23af5b6877fae16b3e5c96f97413de834b84fcafb48b480` |
| `seed_44123.zip` | 1,309,335 | `34e99a02cb93562962ae0a33ad28c79fe97cf2f143a821dd0449f68f32857d75` |
| `seed_44129.zip` | 1,167,705 | `627092e23296a182b7330e63dc1914b80af81d33eda66655e11c0e2fc0fc6e2a` |
| `seed_44131.zip` | 4,039,080 | `b63ad0e9de892f11f6e8fd0019d4f33b079774ebc07a337a17b7db07589721bd` |
| `seed_44159.zip` | 3,493,154 | `fd0334d788ebb6407ac8d73006439ff542454fdf94dc8c708da1fc8996c4f690` |
| `summary.json` | 2,672,817 | `946de01d4aa701229b5c17217fe4b4a65e782f33abc1be28cc8bc99ed54f75b0` |
| `verify_report.json` | 240,475 | `9390bef0b7ec0b17dcebe1d68fe8fd6aade8f8a1659f78945e395a0ead53981c` |

`summary.json`, `SHA256SUMS` and `verify_report.json` were written as CRLF text on Windows (`Path.write_text`). They are stored byte-exact in git through `fkc044/.gitattributes` (`results/** -text`). The first results commit `79a8301` held LF-normalised copies of these three files; use the final commit.

`SHA256SUMS` lists every file except `verify_report.json`, which the verifier wrote after the run. The locked `PROTOCOL.json` `archive_layout` says "every other file"; the verifier excludes its own report by design.

## 0. Mandatory Disclosures & Claim Boundaries

### 0.1 Process

- **Single attempt.** No confirmatory seed was executed at any scale before the lock commit `5776b21`. The confirmatory command ran once, and its outputs were neither edited nor regenerated.
- **Registry after code.** The registry was written after the Core v1.8.0 implementation and the first pilots, which reverses the FKC-043 order (registry before code). Pilots used separate seeds.
- **Changes made after pilots and before the lock:**
  - **H2** was re-specified as a `MECHANISM_CHECK` (witness-intact rematerialisation only). The pre-lock review showed, partly from pilot audits, that the earlier H2 was largely true by construction.
  - **Re-proof retry rule** (`e2.evaluation.reproof_rule`): a sampled relation not PROVED is retried once with the tool-DAG budget. A pilot relation was UNRESOLVED at `6000/512/500000` and PROVED at the larger budget.
  - **Verifier-only definitions** were added: `full_set_reproof_rule`, `theory_wall_reproduction`, `law_shape_final`, `audit_counts`.
  - Margins, thresholds, comparators and seed counts were retained. H2's measured endpoint and kind, and H1's effective re-proof rule (the retry), did change before the lock in response to pilot evidence. The registration is prospective for the confirmatory seeds but not blind to pilot outcomes.
  - The pilot H4 `join_r` non-inferiority was known to fail (0/3 seeds) before the lock, and H4 was kept as registered.
- **Verifier independence is partial:**
  - The runner's author (Lead) contributed verifier code three times: while the verifier's author was quota-blocked, for the re-proof retry rule, and for the final recheck fixes after the author's second rejection.
  - This is offset by an independent reviewer (`fkc044-verify-review`: `FAIL` → `FAIL` → `PASS`, see `REVIEW_RECORD.md` §2.2) and by 14 forged pilot archives, each run against the verifier version current at the time of its test.
    - 13 fail with precise mismatches: the reviewer's c1–c7 and n2, and the author's controls a–e.
    - The wall-clock forgery n1b is reported by the descriptive sign check (0/3 agreement) rather than failed, as registered.
    - Later verifier edits only added or tightened checks, with two exceptions:
      - an evaluation relation that stays UNRESOLVED outside the registered sample no longer fails;
      - the recomputed `registration_locked_and_clean` no longer depends on current-tree drift, which still fails under `--require-clean`.
    - After the confirmatory run, the reviewer's decisive forgeries c1–c4, c6 and c7 were re-run against the final verifier (the code of `5776b21`). All six exit 1 with precise mismatches: c1 6, c2 11, c3 10, c4 1 (`prospective_input_equals_reproduction:new_rep`), c6 8, and c7 19 (including `operational_law_reproved_against_tool_dag`).
  - The verifier re-executes the registered configuration with `protomind_core` itself, so it is not independent code (declared limitation).

### 0.2 `H2` is a mechanism check, not evidence of knowledge preservation

The admission gate applies the deletion predicate to construction candidates (`DESIGN.md` P2), so fewer witness-intact rematerialisations are predicted by design. In operation:
- COHERENT had **0** witness-intact rematerialisations on all 7 seeds, against REVISE_V17's `401, 700, 721, 141, 308, 527, 562`.
- COHERENT's few re-entries (`1, 3, 8, 3, 0, 0, 3`) are all witness-broken, that is, legitimate re-introductions after a change of accessibility.
- The ablation without the gate (`COHERENT_NO_GATE`) has `27`–`350` witness-intact events per seed, so the gate is the operative mechanism. Without semi-naive Δ (`COHERENT_NO_DELTA`) there are `0`–`2`.

E2 totals over 7 seeds:

| Arm | Witness-intact | All rematerialisations |
| --- | ---: | ---: |
| COHERENT | 0 | 18 |
| `COHERENT_NO_DELTA` | 3 | 156 |
| `COHERENT_NO_SCHEDULE` | 0 | 33 |
| `COHERENT_NO_GATE` | 1,160 | 1,220 |
| REVISE_V17 | 3,360 | 3,855 |

Δ reduces repeated work even where the gate already prevents witness-intact re-entry.

An intact witness means only that the old proof's rule keys are present in the recorded expansion input; it does not mean the current bounded, ordered search must find the proof. Zero is therefore strongly favoured by design but not guaranteed. RAW also shows almost no churn (`0`–`4` per seed, all unrecorded) without solving accumulation, so low churn alone says nothing about growth.

H2 shows that the mechanism works as designed. It does not show that the suppressed constructions were unnecessary in every operational sense or that knowledge is preserved; those questions belong to H4 and H5.

### 0.3 `H4` is `NOT_SUPPORTED`: the cost of coherence (primary negative finding)

- **`join_r` (reducing-law joinability) non-inferiority fails against both comparators:** 3 of 7 seeds vs RAW (`p = 0.711`) and 2 of 7 vs REVISE_V17 (`p = 0.945`). Pooled over the 14,725 evaluation relations, frozen COHERENT theories join `4,055`, against RAW `4,417` and REVISE_V17 `4,495`.
- **Without the margin,** COHERENT's `join_r` rate is lower than RAW's on 6 of 7 seeds and lower than REVISE_V17's on 7 of 7. This is not a low-power ambiguity. The registered tests nonetheless establish only that non-inferiority is not established, not inferiority.
- **`join_r` is not independent of the gate machinery:** it uses the gate's own `AccessibilityGate` `J` routine with reducing laws only, and `acc` uses the same bounded procedure with balanced laws.
- **`acc` (bounded accessibility with reducing and balanced laws) non-inferiority passes** (7/7, `p = 1/128` against each comparator). However, COHERENT's `acc` rate is **below REVISE_V17 on all 7 seeds**, by `0.12`–`1.96` percentage points. That is inside the registered 2-point margin, but with thin margins on seeds `44111` (`0.0004`) and `44119` (`0.0009`). Against RAW the sign is mixed.
- **Attribution by ablation** (pairwise COHERENT − ablation on `join_r`):

| Ablation | COHERENT higher / lower / tied | Mean difference |
| --- | --- | --- |
| `COHERENT_NO_GATE` | 0 / 7 / 0 | `−0.0288` |
| `COHERENT_NO_SCHEDULE` | 1 / 5 / 1 | `−0.0186` |
| `COHERENT_NO_DELTA` | 0 / 1 / 6 | `−0.0001` |

- **The ablations are registered bundles, not single switches.**
  - `COHERENT_NO_GATE` removes the gate *and* restores the v1.7.0 exclusion of base laws from Phase 2 (`phase2_exclude_base = not gate_on`).
  - `COHERENT_NO_SCHEDULE` replaces unexamined-first reconsideration with v1.7.0 largest-first and drops the examined-law memory.
- The pilot (`n = 3`) attributed the loss to the gate alone, with the schedule within `0.0006`. The confirmatory data show that **both the gate bundle and the schedule bundle reduce `join_r`**, so the pilot attribution was incomplete.
- The archive does not isolate how much of the loss comes from withholding laws that have balanced-law proofs, and how much from changed revision or downstream construction.
- **Shift of explanation routes** (pooled `acc_by_class`): compared with REVISE_V17, COHERENT has 440 fewer `J` (reducing-law join) explanations, 248 more `S` and 64 more `L`, for a net `acc` of −145.
  - *Inference, not proved:* the gate withholds reducing laws that are already accessible through balanced laws (`EQ`, `S`); the bundling above means other contributions are not excluded. A reducing-only explainer cannot use those routes, and only part of the lost reducing-law explanations is recovered through balanced routes.
  - Why the schedule lowers `join_r` is **not established** (open problem).

### 0.4 Thin and borderline results

- **H5 discovery vs RAW** passed on exactly the minimum of 6 of 7 positive seeds (`44129`: `−16.28` with the margin), `p = 0.0234`. Without the margin, COHERENT discovered more than RAW on 5 seeds (`+4` to `+131`) and fewer on 2 (`−49`, `−81`).
- **H5 discovery vs REVISE_V17** is 7/7 with the margin. Without it, COHERENT discovered more on 4 seeds and fewer on 3 (`−4`, `−49`, `−76`); seed `44159` passes by `2.88` discoveries.
- **H5 establishes non-inferiority of discovery, not improved discovery.** It holds for the registered 24-period allocation cap. It does not show comparable law novelty or equal total compute.
- **`discovered_unique` counts distinct encountered expression IDs.** These include the two seeded primitives K and S (`core.py` `self.discovered = [0, 1]`), so the count is not a count of independently discovered theorems.

### 0.5 What "smaller inventory" means

The gate decides what is materialised, so a smaller inventory is in part a design consequence. It is evidence of sustainable development only together with retained explanatory and exploratory capability:
- **Retained within the 2-point margin:** knowledge reachable by the registered bounded accessibility procedure (`acc`), and closed-loop discovery (H5).
- **Not retained:** knowledge reachable by reducing-law joinability (`join_r`).

The compaction (E2 median inventory `653` vs REVISE_V17 `1,753` and RAW `2,624`) is therefore **not free**.

**H3 and H5 show finite-horizon savings against these comparators, not bounded growth.**
- COHERENT's inventory still grew from P20 to P24 on every seed in E2 and E3 (for example, E2 `44131`: `875` → `1,979`; E3 `44159`: `394` → `688`), as did every other arm.
- RAW is an accumulation reference, not a competitive compact-theory baseline.
- REVISE_V17 is the relevant predecessor, but its largest-first, memoryless Phase 2 and base-law exemption differ from COHERENT's reconsideration policy.
- There is no size- or coverage-matched comparator and no closed-loop (E3) ablation.
- `final_op_bytes` measures the registered theory payload, not the whole learning state: the upstream endogenous state keeps its own records of ground relations and proved laws.

### 0.6 Cost accounting

- **`theory_wall_sec`** = OnlineTheory `refresh_wall_sec` − `audit_emit_wall_sec`.
  - Includes construction, gate, revision (including serialisation of the revision audit inside `revise_knowledge_state`) and metadata maintenance.
  - Excludes building and emitting the cycle audit, revision sink work, endogenous base extraction, rollout, prospective evaluation, and in E3 the hit-count pruning and the snapshot and feedback work outside `refresh`.
- **`theory_vops`** counts expansion and revision verifier db_ops; **the gate's proof search is not included**, nor are structural proof search, endogenous verification or evaluator verification. The large `theory_vops` reduction (median `0.58 M` vs REVISE_V17 `3.79 M`) therefore overstates the saving. The wall-time comparison in H3 includes the gate.
- **H3's time result is a refresh-time result on this setup.** It is not a total-compute measure, a portable speed-up or an equal-CPU comparison.
- **Wall-time conditions:** wall time was measured with 7 concurrent workers on a 16-core machine and depends on load. The verifier's own re-execution reproduced the sign of REVISE_V17 − COHERENT theory wall time on 7 of 7 seeds (archived `3.47`–`30.23 s`, re-executed `3.24`–`29.01 s`).

### 0.7 Provenance and level of achievement

| Provenance | Components |
| --- | --- |
| `CORE_GENERATED` | Every law, revision decision and exploration step in the archives, produced by the Core from its own S/K exploration (no external laws, no heterogeneous fusion) |
| `HUMAN_SPECIFIED_PRIOR` / `EXTERNAL_RESEARCH_AGENT` | The coherent mechanism (admission gate, semi-naive Δ, unexamined-first schedule, touched reset, revision rules, all budgets), designed by the research team (`DESIGN.md`) |
| `EVALUATOR_ONLY` | The E2 evaluation set (post-freeze edges), the `join_r` and `acc` evaluators, and the RAW, REVISE_V17 and ablation comparators |

The Core did not discover the regulation mechanism. FKC-044 shows an externally designed regulation of the Core's own knowledge growth. It does not show construction of new learners or modification of learning rules by the Core.

### 0.8 Scope

- One environment family (pure S/K exploration), 7 seeds, one scale.
- E2 is open-loop: all arms refresh from one exploration stream and do not influence it. E3 is closed-loop: laws feed back into exploration.
- Entailment, gate and accessibility are budget-bounded. "Not explained" means not established within the budget, not proven false.

## 1. Verdicts

All statistics are exact one-sided Wilcoxon signed-rank tests with `n = 7`; the minimum attainable `p` is `1/128 = 0.0078`. Per-seed differences are listed in seed order `44101, 44111, 44119, 44123, 44129, 44131, 44159`.

| Hypothesis | Kind | Criterion (each: ≥ 6 of 7 positive and `p < 0.05`) | Positive seeds | `p` | Per-seed differences | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| H1 | INTEGRITY | E1 and E2/E3 integrity, remediation and coverage (§4) | — | — | all criteria met | **SUPPORTED** |
| H2 | MECHANISM_CHECK | witness-intact rematerialisation, REVISE_V17 − COHERENT | 7 | `0.0078` | `401, 700, 721, 141, 308, 527, 562` | **SUPPORTED** |
| H3 | EMPIRICAL | final inventory, REVISE_V17 − COHERENT | 7 | `0.0078` | `1324, 3531, 3684, 189, 269, 5674, 509` | **SUPPORTED** |
| | | final inventory, RAW − COHERENT | 7 | `0.0078` | `1945, 11758, 4855, 750, 1555, 7562, 1971` | |
| | | theory wall (s), REVISE_V17 − COHERENT | 7 | `0.0078` | `10.83, 28.78, 28.93, 3.47, 3.65, 30.23, 5.22` | |
| H4 | EMPIRICAL | `join_r` rate + 0.02 vs RAW | **3** | **`0.711`** | `−0.0022, 0.0055, −0.0279, 0.0027, −0.0177, 0.0208, −0.0175` | **NOT_SUPPORTED** |
| | | `join_r` rate + 0.02 vs REVISE_V17 | **2** | **`0.945`** | `−0.0067, −0.0047, −0.0380, 0.0017, −0.0165, 0.0121, −0.0213` | |
| | | `acc` rate + 0.02 vs RAW | 7 | `0.0078` | `0.0188, 0.0276, 0.0195, 0.0210, 0.0176, 0.0410, 0.0166` | |
| | | `acc` rate + 0.02 vs REVISE_V17 | 7 | `0.0078` | `0.0069, 0.0004, 0.0009, 0.0180, 0.0188, 0.0137, 0.0109` | |
| H5 | EMPIRICAL | E3 final inventory, RAW − COHERENT | 7 | `0.0078` | `2934, 3435, 6834, 1657, 992, 2074, 11135` | **SUPPORTED** |
| | | E3 final inventory, REVISE_V17 − COHERENT | 7 | `0.0078` | `6495, 801, 4310, 214, 226, 277, 5042` | |
| | | discovered_unique + 2 % vs RAW | 6 | `0.0234` | `104.78, 174.52, 202.46, 12.36, −16.28, 162.88, 81.28` | |
| | | discovered_unique + 2 % vs REVISE_V17 | 7 | `0.0078` | `206.70, 92.20, 80.94, 12.36, 85.64, 71.74, 2.88` | |

## 2. E2 (open loop, one shared stream): medians over 7 seeds

| Arm | Final inventory | Operational bytes | Peak revision input | Theory wall (s) | Theory vops | Rematerialised | Witness-intact | `join_r` rate | `acc` rate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAW | 2,624 | 1,084,193 | 2,624 | 11.62 | 6.70 M | 0 | 0 | 0.2937 | 0.3321 |
| REVISE_V17 | 1,753 | 794,246 | 2,135 | 14.71 | 3.79 M | 594 | 527 | 0.3025 | 0.3567 |
| **COHERENT** | **653** | **310,694** | **693** | **5.89** | **0.58 M** | **3** | **0** | **0.2765** | **0.3371** |
| COHERENT_NO_GATE | 1,377 | 651,663 | 1,624 | 9.93 | 2.20 M | 141 | 133 | 0.3017 | 0.3505 |
| COHERENT_NO_DELTA | 656 | 299,775 | 710 | 8.78 | 1.12 M | 22 | 0 | 0.2765 | 0.3371 |
| COHERENT_NO_SCHEDULE | 749 | 348,156 | 826 | 6.89 | 0.74 M | 4 | 0 | 0.2878 | 0.3403 |

What the ablations show (each ablation is a registered bundle, §0.3):
- **Gate bundle:** the gate together with Phase-2 reconsideration of base laws drives the inventory, rematerialisation and `join_r` effects.
- **Semi-naive Δ:** Δ changes cost (`8.78 s` → `5.89 s`, `1.12 M` → `0.58 M` vops) and repeated work (156 → 18 rematerialisations in total) but not outcome rates (identical medians).
- **Schedule bundle:** the schedule trims inventory and cost slightly and lowers `join_r` (§0.3).

## 3. E3 (closed loop, law feedback into exploration): medians over 7 seeds

| Arm | discovered_unique | Final inventory | Operational bytes | Theory wall (s) | Online law hits | Rematerialised | Witness-intact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RAW | 3,573 | 3,409 | 2,673,749 | 11.86 | 879 | 0 | 0 |
| REVISE_V17 | 3,697 | 1,170 | 910,173 | 11.57 | 890 | 706 | 581 |
| **COHERENT** | **3,704** | **369** | **325,683** | **3.41** | **877** | **1** | **0** |

With feedback, COHERENT's final inventory is a median per-seed `12.4 %` of RAW's (range `5.8`–`18.8 %`) and `31.5 %` of REVISE_V17's (range `6.8`–`55.6 %`), at comparable online law hits and non-inferior discovery (§0.4). REVISE_V17's closed-loop churn (`262`–`2,104` rematerialisations per seed, `203`–`1,859` witness-intact) is absent in COHERENT (`0`–`14`, all witness-broken).

## 4. Integrity (`H1`)

**E1 (fixture seed `44029`)**, all registered criteria met:
- Version and pins: version `1.8.0`; pinned `sk_engine.py` and `verifier.py`; 0 fkc imports; verifier lazy import.
- Verifier controls: control battery 32/32; forged `VerifyCache` rejected.
- Registration: 0 config or default mismatches.
- Entailment index: 0 index mismatches in 540 probes, and a mismatched index raises.
- Audit separation: audit-isolation digest equal; 0 checkpoint audit fields; 0 hit-count keys outside the theory; 0 audit coverage violations.
- Checkpoint round-trip digest equal.
- 0 `eval_demand` calls during refresh; 0 metadata violations.
- Replays: 87 gate witnesses replayed and 6 revision cycles replayed with 0 failures.
- 0 deleted keys in operational state; 0 label violations.
- Scoped knowledge: 0 scoped-certificate failures; 9 conditional Horn certificates.
- v1.7.0 equivalence: 0 differing fields over 3 revision cycles.

**E2/E3 (all 7 seeds, all arms):**
- Replays: 7,988 gate witnesses and 294 revision cycles replayed with 0 failures.
- 0 deleted keys in operational state; 0 label, metadata, law, audit-coverage or runtime violations.
- 0 hit-count keys outside the COHERENT theory.
- 0 prospective leakage keys and 0 re-proof failures in the registered samples.
- At least 96 accounting boundaries per seed, none missing.

## 5. Independent Verification

`fkc044/verify.py` re-executes every E2 seed and every E3 arm deterministically. It compares every archived member byte for byte, excluding wall-clock fields. It also:
- re-proves every operational law of every cycle against that cycle's tool DAG;
- replays every revision log and gate witness;
- recomputes the Phase-2 schedule, examined sets and touched resets;
- rebuilds the evaluation set from raw edges and re-evaluates every frozen theory;
- re-proves all 14,725 evaluation relations: 3 needed the tool-DAG budget, 0 were REFUTED or INVALID, 0 stayed UNRESOLVED;
- re-proves all snapshot laws;
- recomputes every statistic and verdict;
- checks provenance against the lock.

Result: `PASS`, 576,392 checks, 0 failed. Nine declared limitations are listed in `verify_report.json` (`limitations`).

## 6. Answer to the Research Question

*Do autonomous construction and revision work together without unnecessary accumulation, deletion and re-construction cycles?*

- **Supported:** the delete–re-derive cycle of Core v1.7.0 is removed in operation.
  - Witness-intact rematerialisation falls from hundreds per seed to 0, in open and closed loop (H2 mechanism; E3 churn).
  - The knowledge inventory, operational bytes and theory wall time fall substantially, against both no revision and v1.7.0 revision (H3, H5).
  - Closed-loop discovery stays non-inferior (H5).
- **Not supported:** that this happens without loss of explanatory capability.
  - Frozen COHERENT theories explain fewer post-freeze relations through reducing-law joinability (H4 `join_r`).
  - Their bounded-accessibility explanation (`acc`) is non-inferior but lower than REVISE_V17's on every seed.
  - The ablations place the cost in the gate bundle and, unexpectedly, in the Phase-2 schedule bundle.
- **Not shown:** bounded growth. Every arm, COHERENT included, still grew from P20 to P24 on every seed; the savings are finite-horizon savings against these comparators.
- **Next questions this evidence raises:**
  1. Is the `join_r` loss a loss of knowledge or only of its reducing-law form? `acc` and the `J`→`S` shift suggest mostly form.
  2. Can the gate keep a reducing law when it shortens explanations that balanced laws make costly, without restoring churn?
  3. Why does the unexamined-first schedule lower `join_r`?

## 7. Cost Ledger

| Item | Wall |
| --- | ---: |
| Confirmatory run (E1 + 7 seeds × E2/E3, 7 workers) | `351.107 s` run wall; `1,541.42` process-seconds (1.8 % of `86,400`) |
| Strict verification (7 workers) | `279.81 s` run wall |
| Pre-registration work (diagnosis, smoke, equivalence, pilots, historical regressions) | ≈ `7,142` single-process seconds |
| Verifier development and control passes | ≈ `5,168 s` run wall (per-worker sums not measured) |

Reviewer and agent probe runs were not metered. Details: `EXECUTION_STATE.md`.

## 8. Blind Review

Agent `fkc044-blind-review`: a fresh, read-only reviewer that had not analysed the design, runner or verifier before.

**Judgement: the recorded verdicts are scientifically supportable under the locked criteria** (0 CRITICAL / 4 MAJOR / 2 MINOR). The broader claim that Core v1.8.0 preserves explanation while reducing growth is not supported; the defensible result is a trade-off.

What the reviewer did independently:
- rebuilt all seven evaluation sets from archived edges and representation trees;
- replayed all 56,344 archived positive prospective witnesses;
- recovered churn, inventories, refresh times and discovery counts from the archive members;
- enumerated the signed-rank null distributions;
- matched all 12 registered comparisons, the two registry locks, the manifest hashes and all nine listed result hashes.

On information boundaries, the reviewer found:
- every frozen P20 theory equals its P20 cycle state and precedes P24 in the archive;
- every evaluation key is absent from the P20 edge map, all its supporting edges are new, and none is in the endogenous record of ground keys seen by P20, superseded keys included;
- all 1,400 sample indices match the registered draw.

No path was found by which post-freeze data entered a frozen theory. The final representation trees used for the endpoint are registered evaluator-only selection. The tool vocabulary did not change after P20, so E2 tests new observations in an existing vocabulary, not transfer to new tools.

| Finding | Severity | Disposition |
| --- | --- | --- |
| Reducing-law explanation is the main cost of the smaller theory (lower on 6/7 seeds vs RAW and 7/7 vs REVISE_V17 without the margin). `acc` shares the gate's bounded machinery. The no-gate ablation also restores the v1.7.0 Phase-2 base exemption, so the loss is not isolated. | MAJOR | Accepted; §0.3 and §6 rewritten (bundled ablations, unisolated attribution, non-independence of `join_r`/`acc` from the gate machinery) |
| H2 checks the mechanism, not that suppressed construction was unnecessary in every sense. An intact witness does not force the bounded search to succeed. RAW also has no churn. | MAJOR | Accepted; §0.2 extended with the ablation totals and these limits. H2 was already outside the empirical tally. |
| H3/H5 show finite-horizon savings, not bounded growth: COHERENT grew P20→P24 on every seed. There is no size-matched or closed-loop ablation comparator. `discovered_unique` counts expression IDs including two seeded primitives. `final_op_bytes` is the theory payload, not the whole learning state. | MAJOR | Accepted and verified from the archives (all arms grew on 7/7 seeds in E2 and E3); §0.4, §0.5 and §6 narrowed |
| Registration was prospective for the confirmatory seeds but not blind to pilot outcomes; the statement "no margin or decision rule was changed" was too broad (H2's endpoint and H1's effective re-proof rule changed before the lock) | MAJOR | Accepted; §0.1 and `EXECUTION_STATE.md` narrowed. No pre-lock confirmatory run or post-lock rule change was found; the run started 12 s after the lock commit. |
| The cost ledger is honest at its boundary but is not total compute. The `1,541.42` figure is summed elapsed time, not metered CPU. | MINOR | Accepted; §0.6, §7 and the header reworded; excluded components listed |
| DESIGN P2 "materialises iff" should describe the gate decision against a fixed pool, and A2 should separate external audit replay from the operational gate. The registry says `SHA256SUMS` covers every other result file, but `verify_report.json` is excluded. | MINOR | `DESIGN.md` P2 and A2 reworded after the run (wording only). The locked registry text cannot change, so the exclusion is disclosed here and in the archive table. |

Not checked by the reviewer: re-execution of seeds or of the strict verifier, independent SK re-proof of every law and relation, completeness of bounded searches, pilot and historical runs, and off-repository execution records. The chronology supports the stated order but cannot prove that no unlogged run occurred. Full record: `REVIEW_RECORD.md` §3.