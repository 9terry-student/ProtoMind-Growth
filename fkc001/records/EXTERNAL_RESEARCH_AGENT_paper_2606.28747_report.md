<!-- PROVENANCE: EXTERNAL_RESEARCH_AGENT (web-fetch subagent report of arXiv 2606.28747v1, 2026-12-03). Not verified line by line. -->
# Technical report: "Self-Supervised Theorem Discovery in a Formal Axiomatic System" (arXiv:2606.28747v1)

**Read:** https://arxiv.org/html/2606.28747v1, in two passes. The first pass returned the first ~40k of 74.6k characters verbatim and a model-generated summary of the rest. The second pass, using the offset the tool provided, returned the remainder verbatim: the end of Section 5.4, Sections 6 and 7, the references, Appendix A, and Appendix B. Section 1 through the start of 5.4 are verbatim from the first pass. The PDF fallback was not needed. Figures were not inspected as images. Their content is known only from captions and text. Figure 1's axiom wording is partly inferred (see Section 2).

**Rendering caveat:** the HTML conversion doubles many numerals (e.g. "3838", "3030", "2525", "81928192", "20482048"). I read these as 38, 30, 25, 8192, 2048. The first two are supported by the text: 20+10+5+2+1+0 = 38, and 30% of problems is consistent with a 30-problem benchmark. The doubling is an artifact I am inferring, not something the page states.

---

## 1. Authors, date, abstract claim

- **Authors:** Kazuki Ota (University of Tokyo; RIKEN AIP; correspondence ota@mi.t.u-tokyo.ac.jp), Takayuki Osa (RIKEN AIP), Tatsuya Harada (University of Tokyo; RIKEN AIP).
- **Date:** arXiv v1, submitted 27 Jun 2026, category cs.AI. The paper uses an ICML-style template. The target venue is not named in the text.
- **Abstract claim:** an agent that "starts from axioms and inference rules alone" can grow a library of useful theorems by alternating proof search with useful-theorem extraction. The abstract says the agent "discovers tens of thousands of theorems," "finds proofs for human-written benchmark problems," and that the discovered theorems "improve LLM proof performance when provided as prompt lemmas."
- **Note:** the "tens of thousands" figure does not appear anywhere in the text I read. Figure 4 is cited for count growth but no count is given in the body. Treat that number as unverified.

## 2. Formal system

- **Language:** propositional formulas built only from implication (→) and falsity (⊥). Other connectives are sugar: ¬A := A→⊥; A∨B := (A→⊥)→B; A∧B := (A→(B→⊥))→⊥; A↔B := (A→B)∧(B→A).
- **Axioms:** three schemata, Ax1, Ax2, Ax3. The text describes them as weakening, distribution of implication, and contraposition. Ax1 and Ax2 are given explicitly in the Appendix B prompt as A01: A → (B → A) and A02: (A → (B → C)) → ((A → B) → (A → C)). The prompt gives A03 as (!A → !B) → (B → A), with ! for negation. That is the Łukasiewicz third axiom, but it is written with a primitive-looking ¬ while Section 2 defines ¬ via →,⊥. This is a possible inconsistency. The main-text Figure 1 is an image and I could not confirm its exact form.
- **Inference rule:** Modus Ponens (MP), with Hindley–Milner-style unification over formula metavariables. From X→Y and X, derive Y. The prompt's worked example of the unification is loosely worded.
- **Soundness and completeness:** the system is cited as sound and complete for classical propositional logic (Church 1996). Propositional validity is coNP-complete (Cook 1971).
- **What a theorem is:** any formula that appears as the sole element of a stack reached by a legal action sequence. The paper states that a "reached theorem" counts "regardless of whether it matches the original goal formula g." So failed attempts can still produce theorems.
- **Proof representation:** a flat sequence of stack actions in the action set {Ax1, Ax2, Ax3, MP}, plus library actions Thm1…ThmN once they exist. The Figure 2 example is the five-action proof of A→A: Ax1, Ax1, Ax2, MP, MP. The prompt's example uses the RPN form "A01 A01 A02 MP MP".
- **Verification:** a stack-machine checker implementing Ax1–Ax3, library actions, and MP with the same unification. Library theorems are stored with their primitive axiom/MP trajectories, so lemma-augmented proofs can in principle be expanded to axiom-only proofs. The checker is the authors' own implementation. The text does not mention an external proof assistant such as Lean.

## 3. Mathematical foundations

The text gives very few formulas.

- **Stack machine:** a deterministic, goal-conditioned decision process (𝒮, 𝒜, s0, P). 𝒮 is the set of finite formula stacks, s0 is the empty stack, and success for goal g means the stack is exactly [g]. "We do not specify a scalar reward function in this formulation."
- **Reached theorem:** a state whose stack contains a single formula f_t.
- **Generality order:** formula f is more general than h if some substitution of formulas for variables maps f to h. Example from the text: A→A is more general than (A→B)→(A→B). The paper keeps the minimal elements of this order. No formula is given.
- **Reprovability posterior:** for candidate g, with n_g = times sampled as a goal and m_g = times proved, p̂_g = (m_g + 1)/(n_g + 2). This is the posterior mean under a Beta(1,1) prior. Lower p̂_g gets higher priority.
- **Not defined in the text:** novelty, interestingness, usefulness (as a formula), compression, reward, and value function. "Usefulness" is operationalised only through the generality filter, the reprovability ranking, and the benchmark-coverage metric.

## 4. Architecture

- **Policy:** π_θ(A | S, g), where S is the current stack, g the goal, and A an action. It is a Transformer with these settings (Appendix A):
  - embedding dimension 128
  - 4 Transformer blocks
  - 4 attention heads
  - feed-forward dimension 512
  - dropout 0.1
  - learned positional encodings
- **Input:** a fixed-length sequence of 1024 integer tokens. It contains the goal formula, a field separator, the current stack, and padding. Formulas are tokenised at symbol level in reverse Polish notation. Tokens cover implication, falsity, variables, and separators.
- **Output:** a distribution over legal actions. There is one head over the current action space. A legal-action mask, computed from the stack, remaining horizon, and action space, is applied during sampling and in the loss.
- **Generator/prover split:** none. A single policy both proposes goals (via the buffer) and produces proofs.
- **Search:** no tree search. Rollouts sample from the policy for at most T = 7 steps. The paper does not state the sampling temperature, the number of parallel environments, or the random-rollout bootstrap size. MCTS and beam search are not used.
- **Library storage and reuse:**
  - The goal buffer 𝒢 stores every reached theorem. Its lifetime across generations is ambiguous, because Algorithm 2 says "obtain theorem buffer 𝒢" once per generation.
  - At the end of each generation, extracted theorems become new discrete actions Thm1…ThmN.
  - A new policy is trained from scratch for each generation, because the action space changes. Earlier generations are not warm-started.
  - Library theorems are used as lemmas: pushing a theorem action places that theorem on the stack in one step.

## 5. Learning algorithm

- **Objective:** supervised cross-entropy, not RL. There is no reward. Each reached theorem f_t, reached at time t, produces training examples (S_t′, A_t′, f_t) for every 0 ≤ t′ < t. Each example is the stack and action at t′, labelled with goal f_t. The loss maximises log π_θ(A_t′ | S_t′, f_t). This is goal-conditioned supervised learning, in the style of GCSL (Ghosh et al. 2021) and hindsight relabeling (Andrychowicz et al. 2017). The relabeled goals are theorems rather than environment states.
- **Failed attempts:** a failed attempt is still used. Any single-formula stack in the episode is a valid relabelled target.
- **Goal sampling:** episode goals g are drawn uniformly from 𝒢. Random rollouts bootstrap 𝒢 at the start.
- **Curriculum:** there is no difficulty curriculum. The only staging is the generational library expansion.
- **Training loop (Algorithm 1):**
  1. Initialise the policy for the current action space.
  2. Bootstrap 𝒢 with random rollouts.
  3. For each iteration, reset D_train to ∅.
  4. For each episode, sample g from 𝒢 and roll out π_θ(·|S,g) for T steps.
  5. For each reached theorem, add it to 𝒢 and add its prefix examples to D_train.
  6. Update π_θ by cross-entropy on D_train.
  
  D_train is reset each iteration, so training data does not accumulate across iterations. 𝒢 persists.
- **Expert iteration:** this is the closest fit. The "expert" is the proof-prefix relabelling and the "iteration" is the generational library. The text does not use the term.
- **Multi-generation loop (Algorithm 2):** train a policy on 𝒜, extract the top-N theorems from 𝒢, add them to 𝒜, and repeat.
- **Extraction schedule:** the number of theorems added in each generation is 20, 10, 5, 2, 1, 0 for generations 1 through 6. The final library has 38 theorem actions. The text does not explain why this schedule was chosen, and the 0 at generation 6 is not discussed.
- **Self-generated data:** all training data comes from the agent's own rollouts. No external proof corpus or training problem set is used.

## 6. Experimental methodology and results

**Compute and hardware:** not stated in the text I read. The only budget information is the per-generation schedule. The text has no wall-clock time, GPU type, or number of seeds or runs.

**Training schedule (Appendix A):**
- 25 iterations per generation
- 8192 episodes per iteration
- maximum episode length 7 steps
- episodes processed in batches of 2048
- stated upper bound of 25 × 8192 × 7 = 1,433,600 simulator steps per generation. That is an upper bound, not a count of actual steps.
- Adam, learning rate 0.001, training batch size 512, one epoch per iteration
- A new policy is initialised for each generation.

**Benchmark:** 30 human-written propositional problems derived from Kleene's *Introduction to Metamathematics* (1952), curated by Poesia et al. (2024). The benchmark is not used for training or library construction. Problems are used only for evaluation.

**Metrics:**
- Count of discovered theorems (abstract: "tens of thousands"; body: no number)
- Benchmark coverage by the discovered set: stated as 30%, and Figure 5's caption says "finds Hilbert-system proofs for 30%". The two phrasings differ.
- LLM single-shot solve rate with and without library lemmas (Figure 6, no numbers in the text)

**Results reported in the text:**

| Result | Value in text | Notes |
|---|---|---|
| Library size | 38 theorem actions | 20+10+5+2+1+0 |
| Benchmark coverage by discovered set | 30% | Figure 5 caption: "finds proofs for 30%" |
| Best GPT baseline (GPT-5-high, no lemmas) | "about 23%" | Single-shot; no best-of-k |
| Discovered-theorem count | Not stated in text | Abstract says "tens of thousands" |
| Figure 4 (counts by generation) | Not stated in text | Only described as increasing |
| Figure 6 (lemma vs no-lemma, GPT-4o and GPT-5 variants) | Not stated in text | Only described as improving |

Interpreting the percentages on a 30-problem benchmark: each problem is 3.3 percentage points. The 30% figure therefore corresponds to 9 of 30, and 23% to about 7 of 30. Both are my inference; the text does not give the counts.

**Baselines:** only GPT models. GPT-5 is evaluated at low, medium, and high reasoning effort. GPT-3.5 and GPT-4o are cited, and GPT-4o appears in Figure 6. No baseline uses the same stack machine, a random or enumerative prover, or Minimo or Kasriel et al. None of the ablations below are reported.

**Ablations:** none reported. The text does not test removing relabelling, the generality filter, the reprovability ranking, the library, or the schedule.

**Qualitative (Section 5.4, Tables 1–2):** three goals that GPT-5-high failed without lemmas and solved with them. The first proof uses Ax1, Thm1, Thm2, MP, Ax2, MP, MP, which is seven actions, the full horizon. Thm1 is ¬A→(A→B), the principle of explosion. Thm2 is (A→(B→C))→(D→((A→B)→(A→C))), which the authors say does not occur in the benchmark. These are three hand-picked examples, not a systematic evaluation.

## 7. Interestingness, redundancy, saturation

- **Interestingness:** no formal measure. Two proxies: the benchmark coverage (30%), and a qualitative claim that some theorems are "human-interpretable" (Thm1, Thm3) while others are "not obvious at first glance" (Thm2, Thm4, Thm5). No human evaluation is reported.
- **Redundancy:** handled only by the generality order. Only minimal elements are kept, so more specialised theorems are removed. The text does not say how alpha-equivalence (renaming of variables) is handled, whether duplicates are collapsed, or whether a theorem that is a trivial instance of an axiom schema is excluded. These are open questions for a redesign.
- **Saturation:** the library schedule (20, 10, 5, 2, 1, 0) decays and reaches zero at generation 6. The text does not analyse whether this reflects saturation of the search or a fixed schedule set by the authors. The schedule looks hand-set, so the decay may be imposed rather than observed.

## 8. Limitations and weaknesses

**Authors' stated limitations:**
- Experiments use a single axiom system, a Hilbert system for classical propositional logic.
- Generalisation to first-order logic, set theory, and wider mathematics is untested.

**Weaknesses I see (my assessment, not the authors' words):**
1. **Enumeration vs discovery.** With no reward and any single-formula stack counting as a "theorem," the process is effectively a learned sampler over short proofs. The paper does not compare against a plain bounded enumeration of proofs of length ≤ 7, or a random-policy baseline beyond the bootstrap. Without that, the learned component's contribution is unmeasured.
2. **Horizon bound.** The 7-step episode cap limits the complexity of theorems discoverable without library actions. The worked example uses the full seven steps, so the library is doing the work of reaching deeper proofs. Scaling is not tested.
3. **Library schedule is hand-set.** The extraction counts per generation are fixed inputs, not learned or stopped by a criterion. The number 38 therefore reflects the chosen schedule.
4. **Hyperparameter selection unclear.** It is not stated whether the schedule, horizon, or iteration count was tuned against the benchmark. If it was, the "held-out" claim is weaker.
5. **Benchmark coverage is ambiguous.** The text says the discovered set "covers" 30%, while the caption says the agent "finds proofs" for 30%. It is unclear whether this is coverage by the library or by the agent's own search. The paper does not report the 30% with and without the library, so the library's contribution to the benchmark score is unmeasured.
6. **LLM lemma comparison.** The baseline and lemma conditions are single-shot. There is no compute-matched comparison, no control with random or textbook lemmas, and no variance or significance. Figure 6 has no numbers in the text.
7. **Interestingness is not evaluated by humans.** "Meaningful from a human perspective" rests on benchmark coverage and three examples.
8. **Independence claim.** The benchmark is used only for evaluation, which is good. But the prompt's lemmas L01 (equal to Thm3 up to renaming) and L02 are not the same as the Table 2 library, so the prompt-lemma experiment should be checked for which lemmas were actually supplied.
9. **Figure cross-references.** Section 5.2 cites Figure 5 for count growth; the caption of Figure 4 is the count figure, and Figure 5 is the success-rate figure.
10. **Verification.** The checker is the authors' own. The paper's claim that discoveries "remain formally verifiable" is only as strong as that checker. No external proof assistant is used.
11. **Metric reporting.** Only 30 problems, no confidence intervals, and no compute or wall-clock cost.

## 9. Appendices

- **Appendix A (Experimental Details):** the training schedule, Transformer settings, optimiser, token format, legal-action mask, and per-generation policy initialisation, all listed in Sections 4–6 above. No pseudo-code beyond Algorithms 1 and 2 in the main text. No example theorems beyond Tables 1–2. No compute, hardware, or seed information. Per-generation episode counts of batches are as described.
- **Appendix B (Prompts):** the LLM prompt template. Axioms A01 (A→(B→A)), A02 (distribution), A03 ((!A→!B)→(B→A)). MP is described in words. Lemmas are supplied as L01 = (A→B)→((C→A)→(C→B)) and L02 = (A→(B→C))→(B→(A→C)). The output must be an RPN sequence between <final_answer> tags. The worked example is "A01 A01 A02 MP MP" for A→A. The target problem is (A→B)→((B→C)→(A→C)). The baseline uses an empty lemma list. The prompt text is available in full at the appendix link, and no further results are in it.

**Not in the text I read:** a proof of any discovered theorem beyond those in Tables 1–2; the full list of discovered theorems; the sampling temperature; the number of random-rollout bootstrap episodes; the number of seeds; any compute budget.

## 10. Related work the authors cite as most relevant

- **Kasriel et al. (2025), "Usefulness-driven learning of formal mathematics":** closest. Discovers theorems from axioms, reuses them, and judges usefulness with an LLM judge. The present paper instead tests usefulness as a lemma for LLM provers.
- **Poesia et al. (2024), *Learning formal mathematics from intrinsic motivation* (Minimo):** source of the 30-problem benchmark. Not compared as a method.
- **Wu et al. (2021), TacticZero; Laurent & Platzer (2022); Dong & Ma (2025), STP; Zhao et al. (2025), Absolute Zero; Lample et al. (2022), HyperTree:** self-play and intrinsic-discovery approaches.
- **Andrychowicz et al. (2017), HER; Ghosh et al. (2021), GCSL:** hindsight relabeling and goal-conditioned supervised learning.
- **Wang et al. (2024), LEGO-Prover; Yang et al. (2023), LeanDojo:** library learning and lemma retrieval.
- **Han et al. (2022); Polu et al. (2023); Xin et al. (2024), DeepSeek-Prover; Zimmer et al. (2025), Bourbaki; Hubert et al. (2026), Olympiad-level formal reasoning with RL (AlphaProof):** learning-guided Lean provers.
- **Trinh et al. (2024), AlphaGeometry:** named in the introduction for synthetic-data geometry proving.
- **Kaliszyk et al. (2018); Dong & Ma (2025):** RL and conjecturing for theorem proving.
- **Curry–Howard references:** Howard (1980); Sørensen & Urzyczyn (2006), with Hindley (1969), Milner (1978), Damas & Milner (1982) for unification.

DreamCoder is not cited in the text I read. The text does not mention it.

---

## Summary for the redesign

The paper's core contribution is a stack-machine view of Hilbert-system proof, a goal-conditioned supervised self-imitation loop over reached theorems, and a generational library of at most 38 extracted theorem actions. The reported evidence is limited: a 30-problem benchmark, one axiom system, GPT-only baselines, no ablations, no compute details, and three hand-picked qualitative examples. The key values for a redesign are the 7-step horizon, the hand-set 20/10/5/2/1/0 schedule, the reprovability prior (m+1)/(n+2), and the generality-minimal filter. The "tens of thousands" figure and the Figure 6 numbers need to be obtained from the full figures or the authors before they are relied on.

**URLs read:** https://arxiv.org/html/2606.28747v1 (offset 0 and offset 39956).
