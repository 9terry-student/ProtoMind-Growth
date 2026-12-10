# FKC-044 Design Record — Coherent Construction and Revision (Core v1.8.0)

Status: design derived from an exploratory diagnosis of Core v1.7.0 (Section 1). Everything in
Section 1 is post hoc and exploratory; nothing in it is a confirmatory result. Hypotheses that are
tested confirmatorily are registered separately in `fkc044/registry/`.

## 1. Exploratory diagnosis of the FKC-043 delete/re-derive cycle

**Instrument.** `fkc044/diagnostics/diag_churn_v170.py` runs the frozen FKC-043 E4
`ENDO_CARRY_REVISE` configuration on the unmodified Core v1.7.0 (`6a45e11`) and wraps the two
instance methods `expand_equational_knowledge` and `revise_knowledge_state` (no Core change). For
every refresh cycle it classifies each law of the revision input that was not carried from the
previous cycle, tests its accessibility from the theory that existed *before* construction
(the construction input `W = base ∪ carried`), and records its fate in the same revision.

**Seeds.** `43019` and `43049` (FKC-043 confirmatory seeds; FKC-043 is closed, so this is a post hoc
analysis of a finished phase) and `44017`, `44021` (FKC-044 pilot seeds, disjoint from the FKC-044
confirmatory seeds). **Identity check:** the instrumented runs reproduce the FKC-043 archive
exactly where comparable (`43019` re-derivation counter `[0, 7, 43, 342, 2402, 13188]`; `43049`
P20/P24 active laws `7,936`/`32,949`), so the instrument does not change behaviour.

**Findings (totals over the six cycles; `bidir` = bounded bidirectional search with the E4
Phase-2 budget on a deterministic sample of ≤150 laws per cycle).**

| Quantity | `43019` | `43049` | `44017` | `44021` |
| --- | ---: | ---: | ---: | ---: |
| first-time derived laws | 241,350 | 71,046 | 3,288 | 4,091 |
| of which have a parent modified in the previous revision | 66% | 71% | 15% | 36% |
| of which removed or modified in the same revision | 80% | 72% | 59% | 74% |
| bidir-accessible from `W` (sample) | 58% | 74% | 59% | 53% |
| re-derived after deletion (all deletion types) | 15,606 | 3,235 | 536 | 432 |
| re-derived `DELETE_EQUIVALENT`/`DELETE_JOINABLE`/modified originals removed again in the same cycle | 100% | 100% | 100% | 100% |
| re-derived laws bidir-accessible from `W` (sample) | 34/35 | 41/41 | 142/142 | 79/79 |
| base laws re-extracted after deletion | 139 | 64 | 54 | 61 |
| P24 expansion / revision verifier ops | 221.4 M / 8.7 M | 98.3 M / 5.2 M | 3.8 M / 0.35 M | 2.7 M / 0.39 M |

`99%+` of derived laws come from `crit_pair`. In all four seeds the joinability prefilter of
construction (6-step leftmost-outermost normalisation with the expansion rule order, reducing
rules only, applied to `crit_pair` only) accepted every one of these laws, while revision then
deleted most of them by criteria that construction never applies.

**Causes identified (exploratory):**

1. **Asymmetric admission and deletion criteria.** Construction admits a verified candidate unless
   it is 6-step joinable under one rule order; revision deletes it when its normal-form pair is an
   existing law (including balanced laws), when it is joinable under the revision rule order, or
   when a short bidirectional proof exists. Laws constructed in cycle `t` are therefore deleted in
   cycle `t` ("construct-then-delete"), and deleted laws re-enter in later cycles ("delete/re-derive").
2. **Naive recomputation.** Construction forgets which premise combinations it has already
   processed: in every cycle all critical pairs among all carried laws are regenerated and
   semantically re-verified. Re-derivations are the visible part of this recomputation.
3. **Revised laws as new parents.** Modified laws are new syntactic premises; their critical pairs
   with the rest of the theory are mostly consequences that are already accessible.
4. **Base re-supply.** Deleted base laws are re-extracted from `PersistentEndoState` in every cycle
   and deleted again.
5. **Budget-maintained laws.** The fixed Phase-2 budget (`200`, largest first, no memory) leaves
   tens of thousands of laws unexamined (e.g. `49,161` first-time derived laws in `43019` kept
   without any decision) and re-examines the same largest laws every cycle.

The FKC-043 counter `rederived_after_delete` counted, in each cycle, every revision-input law that
had ever been deleted, including carried laws that had re-entered earlier; it therefore mixes new
re-introductions with laws already carried, and with base re-extraction.

## 2. Definitions

- **D1 Terms and model.** Terms are built from the promoted tool constants `c_0 … c_{n-1}`, binary
  application and variables. `M` is the pure `{S, K}` model in which `c_i` denotes its verified SK
  DAG. A law `ℓ = (l, r)` is *semantically verified* when `verify_open_equiv_db` returns `PROVED`
  (`HUMAN_SPECIFIED_PRIOR` verifier, bounded).
- **D2 Theory.** A finite set `T = R ∪ E` of semantically verified laws; `R` reducing
  (`|r| < |l|`, `vars(r) ⊆ vars(l)`), `E` balanced (`|l| = |r|`, `vars(l) = vars(r)`). Keys are
  canonical (`_orient_law` orientation, `_norm_law` variable numbering).
- **D3 Entailment.** `T ⊢ ℓ` in equational logic (Birkhoff). Distinct from semantic equivalence
  `M ⊨ ℓ`: `T ⊢ ℓ ⇒ M ⊨ ℓ` (soundness), not conversely.
- **D4 Bounded accessibility `Acc(W, ℓ)`.** A fixed procedure with outcome in
  `{MEMBER, J, EQ, S, L, ⊥}`:
  `MEMBER` (key of `ℓ` is a law of `W`);
  `J` (`nf(l) = nf(r)` under the reducing laws of `W`, leftmost-outermost, canonical revision rule
  order, at most `k_rw` steps per side);
  `EQ` (the oriented normal-form pair `(nf(l), nf(r))` is the key of a law of `W`);
  `S` (bounded bidirectional search with `R` forward and `E` in both directions finds a proof of at
  most `s` steps; node budget `n_max`, term-size bound `z_max`);
  `L` (the search finds a longer proof);
  `⊥` (no proof within budget: *unresolved within budget*, never non-entailment).
  `J`, `EQ` and `S` are exactly the conditions under which v1.7.0 revision deletes a law
  (`DELETE_JOINABLE`, `DELETE_EQUIVALENT`, `DELETE_ENTAILED_SHORT`); `L` is its deactivation condition.
- **D5 Status relative to a theory.** `ESTABLISHED_ENTAILED` (replayable proof), `ESTABLISHED_NOT_ENTAILED`
  (a countermodel of `T` falsifying `ℓ`), `UNRESOLVED_WITHIN_BUDGET`. Semantic statuses (`PROVED`,
  `REFUTED`, `INVALID_EVIDENCE`, `UNRESOLVED`) are kept separate from these.
- **D6 Processed premise.** A law of the current theory that was a premise of a completed
  construction pass in which it was combined with every other processed law then present.
- **D7 Examined law.** An active law whose Phase-2 reconsideration has run since it last entered
  the active set and since it was last *touched* (D8).
- **D8 Touched.** A law is touched in a cycle when a law that entered the active set in that cycle
  *after the law's examination* can rewrite (one step, any position; balanced laws in either
  direction) a subterm of either side. For a law examined in an earlier cycle this is every law
  that entered in this cycle; for a law examined in this cycle's Phase 2 it is only the Phase-3
  reactivations, because every other entering law was present during Phase 2. A reactivated law
  entered after any examination and is unexamined by D7.

## 3. Assumptions

- **A1** The semantic verifier is sound for `PROVED` (inherited; not re-proved here).
- **A2** Witnesses returned by the bounded accessibility procedure are equational proofs from laws
  of `T` by instantiation, congruence, symmetry and transitivity. The operational gate acts on its
  own search result without a separate replay; archived witnesses are replayed step by step by the
  external audit verifier (`fkc044/verify.py`), which checks this assumption on the archived
  witnesses only.
- **A3** Every inference operator of construction is a deterministic function of its premise
  tuple, *except* the operators with candidate caps (`law_lgg` bucket cap, ground-overlap and
  refutation-specialisation top-k): their candidate sets depend on the whole pool.
- **A4** The semantic verifier is deterministic: the same candidate with the same tool DAG and
  budgets gets the same status.

## 4. Mechanism (Core v1.8.0, `online_theory_mode = "coherent"`)

- **M1 Admission gate (selective materialisation).** Before semantic verification, every
  candidate law of construction is classified by `Acc(W, ·)` against the construction pool `W` at
  the start of the round (carried active laws plus admitted base laws), and every base law not
  already active is classified against the carried active laws alone (base laws are gated before
  the pool is formed, so they do not see each other). `MEMBER`, `J`, `EQ`, `S` and an exact dormant key are *not materialised*:
  the knowledge stays implicit, no semantic verification is spent, and only counts (plus a
  bounded deterministic sample of witnesses for the audit) are recorded. `L` and `⊥` candidates
  are semantically verified and materialised if `PROVED`.
- **M2 Semi-naive construction.** An inference is performed only when at least one premise is
  unprocessed (laws), new (ground relations), or new (refuted-conjecture × tool pairs). Laws that
  enter the theory (admitted, modified, reactivated) are unprocessed; laws that leave it lose their
  flag. No record of a law that left the theory is read by any operational decision. The
  provenance fields of kept laws (`parent_laws`, `revision_parents`) can contain the terms of
  parents that were removed later; they are write-only (used only when audits are emitted),
  bounded by the kept laws and counted in `final_op_bytes`.
- **M3 Revision.** Phase 1 (mutual inter-reduction) and Phase 3 (dormant review) as in v1.7.0.
  Phase 2 examines unexamined laws only (largest first, the same per-cycle budget `b`), base and
  derived laws alike; examined-and-maintained laws keep their decision until touched. Laws kept
  because the budget ran out are counted separately (`phase2_deferred_budget` in the revision
  audit) from deliberate maintenance decisions.
- **M4 Archive separation.** Cycle and revision audits, every refresh snapshot and each period's
  rewrite-trace records are serialised to immutable bytes and handed to an external sink; the Core
  keeps no reference to them and its checkpoint does not contain them. The Core retains only the
  latest snapshot (read by law feedback). Its law hit counts (read by Phase 2) are restricted to
  active and dormant laws after every refresh, so no usage record of a removed law survives.

Cost accounting location: `OnlineTheory.ledger` holds construction, gate and revision costs of
the online theory in every mode. Because `OnlineTheory` calls construction and revision with
`accumulate_ledger=False`, the Core-level counters `endo_conjectures_*`, `revision_*` and
`revision_cycles_count` no longer include online-theory work (in v1.7.0 they did); the
behavioural equivalence digest does not cover these reporting counters.

`online_theory_mode = "revise_v17"` keeps the v1.7.0 construction and revision unchanged
(control). `"raw"` carries the unrevised construction output (v1.6.0 accumulation). The three
components of `"coherent"` can be switched off individually for ablations
(`coherent_gate`, `coherent_delta`, `coherent_schedule`).

## 5. Propositions

- **P1 (implicit knowledge is true).** If `Acc(W, ℓ) ∈ {MEMBER, J, EQ, S, L}` and every law of `W`
  is semantically verified, then `M ⊨ ℓ`.
  *Proof.* The witness is an equational proof from laws of `W` (A2); by soundness of equational
  logic `W ⊢ ℓ` implies `M ⊨ ℓ` because `M ⊨ W` (A1). ∎
- **P2 (complementarity).** For any fixed pool `W` and candidate `ℓ ∉ W`, the M1 gate decision
  passes `ℓ` on iff the v1.7.0 deletion predicate, evaluated for `ℓ` against the rule set `W`, is
  false. Passing the gate is not final materialisation: the candidate still needs a `PROVED`
  semantic verification and may later be subsumed or revised.
  *Proof.* By D4 the gate's rejection classes are the deletion conditions. ∎
  This is definitional: revision evaluates its predicate against the post-construction set (which
  also contains the other new laws and is reduced sequentially), so a gated-in law can still be
  deleted because of *other new* laws, which is newly constructed knowledge changing a decision.
  Phase 2 maintains an entailed law that has online hits (`MAINTAIN_ENTAILED_SHORTCUT`); the gate
  ignores hit counts. In coherent mode a candidate outside the active and dormant sets has no hit
  count (M4), so the exemption cannot apply to it and P2 is unaffected.
- **P3 (what semi-naive construction skips).** Assume A3 for an operator without caps and A4.
  If a candidate `c` is generated by naive construction in cycle `t` but not by M2, then `c` was
  generated, from the same premise tuple, in an earlier cycle `t' < t`, and its outcome then was
  one of: materialised (and is now in `W` or was later removed by revision), dropped by
  construction's own subsumption/minimisation, not materialised by the gate or the joinability
  prefilter, or semantically not `PROVED`. In the last case the outcome
  in `t` would be the same (A4). Hence M2 can lose, relative to naive recomputation, only
  candidates whose *accessibility* changed between `t'` and `t` ("accessibility drift").
  *Proof.* M2 skips a tuple only if all its premises are processed. By D6 and the flag-reset rule,
  processed laws have been continuously present since they were processed, and any two processed
  laws were jointly present in the cycle in which the later of them was processed, where all
  tuples containing it were generated. Deterministic generation (A3) yields the same `c`. ∎
  For capped operators the semi-naive candidate set differs from the naive one in both directions;
  P3 does not apply to them.
- **P4 (bounded operational metadata).** The operational information M2/M3 add is: one processed
  flag and one examined flag per active law, the current ground-relation keys, the current
  refuted-candidate pool keys and one integer (number of processed tools); in addition the Core's
  law hit counts are restricted to active and dormant laws (M4). Each is bounded by the size of a
  current structure; nothing grows with the number of laws ever deleted. All of it is serialised in
  the checkpoint and counted in the operational byte measure (`final_op_bytes`; hit counts and the
  latest snapshot in E3).
  *Proof.* By inspection of the state (`OnlineTheory.to_dict`) and the replacement rules in M2/M3. ∎

## 6. Counterexamples and limits

- **C1 (J is not monotone in the theory).** `R1 = {a → b}`: `a = b` is `J`-accessible.
  `R2 = {a → c, a → b}` with `a → c` first in rule order and `c`, `b` irreducible: `nf(a) = c ≠ b`,
  so `a = b` is not `J`-accessible from `R2 ⊇ R1`. (It is still `S`-accessible: one step.) Bounded
  normalisation with a fixed strategy can therefore lose accessibility when laws are *added*.
  Consequently a deleted law may be re-admitted although every law of its deletion witness is still
  present. Such events are measured (witness-intact rematerialisation, PROTOCOL
  `measurement_definitions`; H2) instead of being assumed impossible.
- **C2 (bounded accessibility is not transitive).** If `ℓ1` is deleted with a witness that uses
  `ℓ2` and `ℓ2` is deleted afterwards with its own witness, `ℓ1` remains entailed by the final theory
  but its composed proof can exceed the bounds. Sequential deletion (v1.7.0 and v1.8.0 alike) can
  therefore produce theories from which a deleted law is no longer accessible within budget; M1
  then re-admits it when it is regenerated (legitimate re-introduction after an accessibility change).
- **C3 (caps).** P3 does not hold for capped operators (A3).
- **C5 (the gate also prunes generation).** `erase_lift` lifts only materialised intermediates; an
  intermediate withheld by the gate is not lifted further, so the gate can remove candidates that
  the naive procedure would have generated from it. Their accessibility is not established; any
  resulting loss is part of what H4 and H5 measure.
- **C4 (touched is an approximation).** D8 inspects one rewrite step at the sides of a law; a new
  law can change the Phase-2 outcome through a deeper step without touching the law. D8 is a fixed
  reconsideration principle, not an invariance theorem.

## 7. Open problems

- Whether an exhaustive (monotone) bounded accessibility check is affordable at the scale of the
  larger seeds, which would remove C1.
- Whether accessibility drift (P3) and C2 cause measurable losses of later knowledge.
- Whether construction and revision under M1–M3 lead to forms of knowledge other than shorter or
  re-oriented representations; this is observed descriptively, not optimised.

## 8. Provenance

- `HUMAN_SPECIFIED_PRIOR`: `{K, S}`, application, normal-order reduction, the semantic verifier.
- `EXTERNAL_RESEARCH_AGENT`: `Acc` (D4), M1–M4, `OnlineTheory`, all budgets and schedules.
- `PROTOMIND_CORE_GENERATED`: the concrete laws, admission and non-materialisation decisions,
  maintain/delete/modify/deactivate/reactivate decisions and witnesses produced when the Core runs
  these procedures on its own experience.
- `EVALUATOR_ONLY`: churn classification, prospective evaluation sets, countermodel audits and all
  statistics.
