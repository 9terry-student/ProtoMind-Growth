# FKC-045 Design Record — Autonomous Knowledge Retention and Accessibility (Core v1.9.0)

Parent: final FKC-044 commit `325dfea` (Core v1.8.0). Registry: `fkc045/registry/PROTOCOL.json`, `fkc045/registry/HYPOTHESES.json`. This record holds the exploratory diagnosis, definitions, mechanism, propositions, counterexamples and open problems; numbers registered elsewhere are cited, not restated.

Research question (from the FKC-045 directive): when should knowledge that is already derivable from the acquired knowledge system be kept or constructed explicitly, and can the Core decide this from its own evidence?

## 1. Exploratory diagnosis of the FKC-044 accessibility loss (post hoc, not confirmatory)

Setting: the FKC-044 E2 open-loop protocol (one feedback-free stream per seed, every arm's `OnlineTheory` refreshes from the same base laws; frozen at P20; evaluated on ground relations of edges first observed after the freeze). Script `fkc045/diagnostics/diag_access.py`; results `fkc045/diagnostics/results/diag_{factorial,experience,use_relative}_<seed>.json.gz` (commit `2d67c4d`). Seed 44123 is an FKC-044 confirmatory seed: the script reproduces the archived FKC-044 values of RAW, REVISE_V17, COHERENT, NO_GATE, NO_SCHEDULE and NO_DELTA exactly (inventory, `join_r`, `acc`, `acc_by_class`, `n_eval = 1964`). Seeds 45007, 45013, 45053 are new. Seed 45061 was started in the full factorial run and cancelled after 78 min with no result (the process was inside an expansion-gate entailment search at 2.5 GB); it contributes nothing to this section.

### 1.1 Single-factor ablations of the v1.8.0 coherent mechanism (`join_r` count at the freeze; final inventory at P24)

| arm (change from COH18) | 44123 | 45007 | 45013 | 45053 |
|---|---|---|---|---|
| `n_eval` | 1964 | 2839 | 2331 | 2396 |
| REVISE_V17 (v1.7.0) | 579 / 491 | 1063 / 16019 | 757 / 9283 | 805 / 5260 |
| RAW | 577 / 1052 | 1021 / 35837 | 740 / 22471 | 766 / 8776 |
| COH18 (v1.8.0 COHERENT) | 543 / 302 | 1023 / 2751 | 628 / 2021 | 669 / 772 |
| gate off only (G0) | 552 / 425 | 1061 / 15130 | 759 / 9497 | 772 / 2347 |
| base laws exempt from Phase 2 only (B0) | 547 / 312 | 1026 / 2924 | 735 / 1938 | 753 / 863 |
| gate off and base exempt (G0B0 = FKC-044 NO_GATE bundle) | 577 / 411 | 1061 / 14743 | 759 / 9461 | 772 / 2244 |
| no examined-law memory (M0 = FKC-044 NO_SCHEDULE) | 543 / 303 | 1009 / 2855 | 719 / 2126 | 741 / 822 |
| no memory, unbounded Phase-2 candidates (M0X) | 543 / 293 | 939 / 2028 | 705 / 1518 | 737 / 710 |
| Phase-2 smallest first (SF) | 499 / 303 | 856 / 2716 | 582 / 2149 | 632 / 767 |
| no Phase 2 (P2OFF) | 547 / 345 | 1027 / 2926 | 736 / 2081 | 754 / 920 |
| naive construction (D0) | 543 / 301 | 1024 / 2866 | 628 / 2217 | 669 / 780 |

Reading (exploratory): the FKC-044 `NO_GATE` arm changed two factors (gate and Phase-2 base exemption, because v1.8.0 exempted base laws whenever the gate was off), so its causal attribution to the gate was not identified. Separately, base-law reconsideration (B0) and Phase 2 as a whole (P2OFF) account for most of the loss on 45013 and 45053 and little on 44123 and 45007; the gate alone (G0) is larger on 45007 and comparable elsewhere, at 1.3–5.5 times the inventory. Removing the examined-law memory alone (M0) gave mixed signs: equal on 44123, lower on 45007, higher on 45013 and 45053. Smallest-first ordering lowered `join_r` on every seed. Naive construction (D0) left `join_r` unchanged. These are post hoc observations on four seeds; the registered attribution tests A1–A5 re-ask them prospectively.

### 1.2 Anatomy of the relations COH18 loses against REVISE_V17

| | 44123 | 45007 | 45013 | 45053 |
|---|---|---|---|---|
| lost / gained `join_r` relations | 36 / 0 | 53 / 13 | 143 / 14 | 148 / 12 |
| COH18 `acc` class of lost relations S / L / NONE | 28 / 4 / 4 | 18 / 19 / 16 | 102 / 11 / 30 | 75 / 25 / 48 |
| lost relations restored by adding REVISE_V17's missing reducing laws | 36 | 48 | 141 | 148 |
| NONE relations entailed with extended budget (600 nodes, size 18, 12 steps) | 0 | 0 | 2 | 0 |
| NONE relations with a 2-element magma countermodel | 0 | 0 | 0 | 0 |

Most missing laws were never in COH18's revision input (construction did not produce them, or the expansion gate withheld them) or were withheld as class `S`. Reading: in most lost relations only the reducing-law representation is absent — the relation remains derivable within two steps through other laws, but forward normalisation by the reducing laws no longer executes it. Two NONE cases (45013) were proved with the extended budget (harder inference paths); for all other NONE cases neither proof nor 2-element countermodel was found, so bounded search failure and non-entailment are not separated. The registered loss anatomy (`PROTOCOL.json` `loss_anatomy`) repeats this analysis prospectively on the confirmatory seeds.

### 1.3 Rejected alternative: use-relative retention

A first prototype kept a derivable reducing law whenever forward normalisation of any observed term used it (keeping the executable form of every used shortcut). `join_r` recovered to REVISE_V17's level (e.g. 45013: 765 vs 757), but the inventory grew to 552 / 14141 / 15407 / 6673 (REVISE_V17 level) and theory wall time reached 345 s on 45013. Use of a rule on some observed term is not evidence that its explicit form is needed: almost every short derivable rule is used somewhere. The prototype was removed from the Core; its results stay in `diag_use_relative_*.json.gz`.

### 1.4 Experience-relative executable retention (ERE, Section 4), exploratory

| | 44123 | 45007 | 45013 | 45053 |
|---|---|---|---|---|
| `join_r` ERE / COH18 / P2OFF / REVISE_V17 | 572 / 543 / 547 / 579 | 1034 / 1023 / 1027 / 1063 | 743 / 628 / 736 / 757 | 764 / 669 / 754 / 805 |
| `acc` ERE / COH18 | 641 / 641 | 1302 / 1301 | 876 / 836 | 895 / 862 |
| final inventory ERE / COH18 / REVISE_V17 | 348 / 302 / 491 | 3062 / 2751 / 16019 | 2911 / 2021 / 9283 | 988 / 772 / 5260 |
| rematerialisations ERE / COH18 / REVISE_V17 | 2 / 3 / 189 | 6 / 22 / 2166 | 2 / 5 / 2536 | 1 / 8 / 991 |
| theory wall s ERE / COH18 | 4.3 / 1.6 | 50.8 / 30.4 | 91.0 / 27.9 | 9.4 / 4.0 |

ERE regains most of the lost `join_r` at 1.1–1.4 times COH18's inventory and 0.06–0.7 times REVISE_V17's. Its margin over P2OFF (no Phase 2; similar size) is thin (+25 / +7 / +7 / +10); its `join_r` is 0.4–1.7 percentage points below REVISE_V17. ERE costs 1.6–3.3 times COH18's theory time.

## 2. Definitions

- **D1 Experience.** `G_t` = `PersistentEndoState.active_tier1_sorted()` at refresh `t`: the oriented ground equations `a = b` (no variables, no primitive `K`/`S`, sizes ≤ `endo_max_pat_size`) that the Core's own explored application edges currently support (reference count > 0), in a fixed order. It is `CORE_GENERATED` observation, already part of the operational endogenous state, and contains no evaluator information.
- **D2 Canonical rule order.** For a set of reducing laws `R` and base keys `B`, `R` is ordered by `(|l|+|r|, |l|, |r|, base flag, stable key(l), stable key(r))` (`_revision_law_sort_key`); priority = position.
- **D3 Normaliser.** `nf_R(t)` applies, up to `online_revision_rw_steps` times, the first applicable step of the leftmost-outermost strategy in which, at each position from the root, the highest-priority rule of `R` whose lhs matches is used (`_make_rw_nf`).
- **D4 Executable relation.** `g = (a, b) ∈ G` is executable under `R` iff `nf_R(a) = nf_R(b)`. `Ex(R, G)` is the set of executable relations.
- **D5 Contribution.** A rule `d ∈ R` *contributes on removal* iff some `g ∈ Ex(R, G)` whose normalisation uses `d` is not in `Ex(R \ {d}, G)`. A reducing candidate `d ∉ R` *contributes on addition* at its canonical position iff some `g ∉ Ex(R, G)` is in `Ex(R ∪ {d}, G)`. Contribution is the existence of one such relation, not a net gain (C1).
- **D6 Experience witness.** For a contribution: the relation, forward step traces of both sides under the changed rule list that meet in one term and use `d`, and the two normal forms under the unchanged list, which differ (addition) or under the list without `d`, which differ (removal).
- **D7 Gate classes.** As in FKC-044 (`MEMBER`, `DORMANT_MEMBER`, `J`, `EQ`, `S`, `L`, `NONE`), plus `U`: a reducing candidate of class `S` that contributes on addition relative to the gate's reducing pool. `GATE_NOT_MATERIALISED = (MEMBER, DORMANT_MEMBER, J, EQ, S)`, `GATE_MATERIALISE = (L, NONE, U)`.
- **D8 Knowledge strata** (directive §3). *Validity*: `PROVED` from `{S, K}` by the semantic verifier. *Entailment*: a replayable equational proof from the acquired laws (2-valued, bounded; non-entailment only by a checked countermodel). *Accessibility*: gate class within the registered budget. *Explicit representation*: membership in the active theory. *Practical utilisation*: execution of observed relations (D4) and, in closed loop, `online_law_hits` and `online_law_evals_saved`. The registered `join_r` evaluator mixes two strata: it counts `MEMBER` (explicit representation) before normalising and `J` (executability), with its own canonical order without base keys.

## 3. Assumptions

- **A1** Every law that reaches the active or dormant theory has been `PROVED` (FKC-044 invariant; checked by `operational_law_violations`).
- **A2** `G_t` is computed before the refresh from the Core's own observations only; evaluation relations are relations first observed after the freeze and are disjoint from every `G_t` up to the freeze (registered `experience_leakage = 0`).
- **A3** The normaliser definition (D3) and the step bound are shared by the gate, the experience coverage in the gate, Phase 2 and Phase 3, and the `join_r` evaluator. The rule pools and priorities differ: the gate uses its own pool with the cycle's base keys; Phase 2 uses the alive active reducing laws; Phase-3 entailment search uses insertion order while its experience coverage re-sorts canonically; the evaluator uses the frozen theory without base keys.
- **A4** Executability of observed relations is a proxy for practical accessibility chosen by the research team; it is not a measure of knowledge content.

## 4. Mechanism (Core v1.9.0, `coherent_retention = "experience"`)

ERE changes three decisions of the v1.8.0 coherent cycle and nothing else:

1. **Admission.** In the base gate and the expansion gate, a reducing candidate classified `S` (short-derivable) becomes `U` and is materialised (then verified like every candidate) iff it contributes on addition to `Ex(pool, G_t)`, where the pool is the gate's reducing laws.
2. **Phase-2 maintenance.** A reducing law with hit count 0 that Phase 2 would delete (`DELETE_ENTAILED_SHORT`) or deactivate (`DEACTIVATE_ENTAILED_COSTLY`) is kept as `MAINTAIN_EXECUTABLE_EXPERIENCE` iff it contributes on removal to `Ex(R_alive, G_t)`; the coverage is updated after every removal in the registered Phase-2 order.
3. **Phase-3 reactivation.** An entailed dormant reducing law is reactivated as `REACTIVATE_EXECUTABLE_EXPERIENCE` iff it contributes on addition to the current active reducing laws.

Every such decision carries a D6 witness in the archived audit; a gate `U` record also carries the class-`S` entailment witness that made the candidate derivable. `coherent_retention = "logical"` passes no experience. Two further switches isolate factors that v1.8.0 bundled: `coherent_base_reconsider` (base laws in Phase 2, independent of the gate; v1.8.0 tied it to the gate) and `online_revision_phase2_order` (`largest_first` | `smallest_first`).

Interface changes (single canonical interface; historical phases run from their own commits): `revise_knowledge_state(phase2_schedule=…)` is replaced by `phase2_order` plus `examined_keys` (memory on iff given) and `phase2_exclude_base`; `admission_gate_cfg` must contain `experience`; `_experience_witness_check` takes the canonical rule list and the step bound. A v1.8.0 caller that sets `coherent_gate = false` must also set `coherent_base_reconsider = false` to keep v1.8.0 behaviour. `_ExperienceCoverage` evaluates contributions incrementally: removing a rule can only change relations whose normalisation path uses it, and adding a rule can only change relations on whose path some subterm matches its lhs; only those are recomputed.

ERE keeps no persistent metadata: the coverage is rebuilt in each refresh from the active laws and `G_t`, and the operational dictionary has the FKC-044 keys. No record of removed laws is read.

## 5. Propositions

- **P1 (soundness unchanged).** Under A1, every law ERE keeps operational is `PROVED`. *Proof.* ERE adds no admission path: `U` is in `GATE_MATERIALISE`, so a `U` candidate is verified like `L` and `NONE` candidates; `MAINTAIN_EXECUTABLE_EXPERIENCE` keeps an active law; `REACTIVATE_EXECUTABLE_EXPERIENCE` moves a dormant law, which came from the active theory, back. ∎
- **P2 (gate–revision coherence within one decision).** A reducing candidate withheld by the gate as `S` does not contribute on addition to `Ex(pool, G_t)`, and a reducing law with hit count 0 deleted in Phase 2 as `DELETE_ENTAILED_SHORT` did not contribute on removal to `Ex(R_alive, G_t)` at its decision. *Proof.* Immediate from the decision rules in Section 4. ∎ *Scope.* P2 is about single decisions against a fixed pool. The gate pool, the Phase-2 alive set and the experience change within and across cycles, so P2 does not exclude a later deletion of an admitted law or a re-admission of a deleted one; whether ERE avoids the FKC-043 construction-deletion-reconstruction cycle is therefore an empirical question (H2, `EMPIRICAL`), and readmissions are split into `experience_old` / `experience_new` (PROTOCOL `measurement_definitions`).
- **P3 (reduction to v1.8.0).** With `coherent_retention = "logical"`, `online_revision_phase2_order = "largest_first"` and `coherent_base_reconsider` equal to `coherent_gate`, Core v1.9.0 takes the decisions of Core v1.8.0 at every refresh. *Proof sketch.* With experience `None` the coverage object is never built, `U` is never returned and both experience actions are unreachable; the two switches then select the v1.8.0 branches (v1.8.0 exempted base laws from Phase 2 exactly when the gate was off). Checked empirically by the registered E1 equivalence against `325dfea` and before the lock on two pilot seeds at full scale (`EXECUTION_STATE.md`). ∎
- **P4 (witness replay).** A D6 witness is checkable without trusting the decision procedure: replay the forward steps with the rules of the canonical list, check that both sides meet and that `d` is used, and recompute D3 with and without `d` to confirm the recorded normal forms and that they differ without `d`. The runner does this with a fresh `_make_rw_nf` normaliser (a second implementation inside the Core); the FKC-045 verifier does it with its own normaliser outside the Core. The negative side (a law deleted or withheld did not contribute) is not witnessed by the Core and is checked only by recomputation in the verifier.

## 6. Counterexamples and limits

- **C1 (non-monotone executability).** `Ex(R, G)` is not monotone in `R`. Constants `1…5`; `R = {[1,[2,2]] → 3}`; `G = {[1,[2,2]] = 3, [1,5] = 4}`; `Ex(R, G)` contains the first relation only. `d = [1,V0] → 4` is smaller than `[1,[2,2]] → 3`, so it precedes it in the canonical order (D2), and both match the root of `[1,[2,2]]`. Adding `d` makes `[1,5] = 4` executable (so `d` contributes on addition) and makes `[1,[2,2]] = 3` non-executable (`[1,[2,2]]` now normalises to `4`). Both laws can be valid at once (then `3 = 4` holds, but no rule joins `3` and `4`). Hence contribution is not net gain, ERE's kept set is not a maximum-coverage or minimum-size cover, and `Ex` can shrink after an admission.
- **C2 (order dependence).** When two reducing laws each make the same relation executable and nothing else, Phase 2 deletes the first examined and keeps the second; which one survives depends on the registered order. The result is a function of order, not a canonical representation.
- **C3 (experience-relative, not absolute, regulation).** The number of experience-justified laws is not bounded by a constant: it can grow with `|G_t|`, which grows with exploration. ERE ties explicit retention to the Core's own experience; it does not cap the theory. Long-horizon behaviour is not established by a 24-period run (directive §7).
- **C4 (proxy).** Executability of observed relations measures one form of accessibility (A4). A law that is never on an observed relation's normalisation path is treated as removable even if it would matter for future experience; ERE preserves the FKC-044 dormant store for costly derivable laws but deletes short-derivable non-contributing ones.
- **C5 (bounded entailment).** Every derivability judgement is bounded and 2-valued; failure to find a proof within the budget is not non-entailment (Section 1.2: almost all NONE cases are unresolved).

## 7. What the registered study asks

HYPOTHESES `H1` (integrity; a prerequisite: if it fails, every other verdict is withheld), `H2`–`H8` (empirical: no return of the delete/re-derive cycle against REVISE_V17, recovery of `join_r` against COH18, non-inferiority to RAW and REVISE_V17, inventory against RAW and REVISE_V17, closed-loop discovery, arm-level utilisation, more `join_r` with fewer frozen laws than P2OFF), `A1`–`A5` (prospective single-factor attribution of the FKC-044 loss), and the descriptive `loss_anatomy`. `COH18_NO_DELTA` is descriptive only. Kinds are never pooled.

## 8. Open problems

1. A retention criterion with a growth bound relative to new information rather than to `|G_t|`.
2. Net-coverage (non-monotone) selection instead of the existence test D5, and its cost.
3. Separating bounded-search failure from non-entailment for the unresolved NONE relations (larger finite models, Knuth–Bendix completion of the frozen theory).
4. Whether experience-justified laws feed later construction more than other laws (`downstream_of_experience` is descriptive only).

## 9. Provenance and cost accounting

- `EXTERNAL_RESEARCH_AGENT`: ERE (D5 criterion, gate class `U`, the two experience actions, `_ExperienceCoverage`), the two isolating switches, all budgets.
- `CORE_GENERATED`: `G_t`, every concrete law, every `U` / maintain / reactivate decision and witness.
- `EVALUATOR_ONLY`: the E2 stream, prospective evaluation, `loss_anatomy`, statistics.
- The Core applies an investigator-designed retention principle to its own evidence; it does not construct that principle.
- Cost: experience coverage runs inside the gate and revision and is included in `theory_wall_sec`; it is not counted in `theory_vops` (verifier operations). `G_t` is part of `PersistentEndoState`, counted in `endo_state_bytes` and in E3 `total_op_bytes`.
