# Prospective interface | Predicting through an unrealized intermediate

Do not change the FKC-130 action policy, interpreter or timing. The only new live
computation is a prospective, nonacting calculation in the candidate. No additional
steps, replay, fitness labels, normalization or calls to the world. No procedure search.
The caller supplies the existing signed domain opening, current per-head models and
exact pre-observation forms. No function here mutates a source; charge only the supplied
Counter. P's arithmetic reader does not import operational code or invoke predictions.

## T, fkc131/operational/twice.py only

Use only .formation checksum, exact, .forward project and .domain _prefix, _bucket, _role.
Export commit(block, f, x, g, models, read, bounded, digest, known, cost).
The caller is inside ChoiceBook.open on an actual selected and uncached APPLY f(x),
after choosing, before seeing its outcome. g is the remaining top of the real stack
or None. Eligibility exactly f>=2, f!=x, g is not None and g>=2. g may equal f or x.
If ineligible return None with zero charges. If eligible return a dict as below, even
for a guard failure or if a program is absent. No new bank entries, no use of cache
answers or future decisions. Use only the stated short learned programs.

Call project(program, operand, bounded, cost, "twice_"+label). It returns
(state,word); a syntax is present iff state=="available". The statuses and charges
are unchanged. For every slot store [state, digest(word) if word is not None else None,
bool(word is not None and word not in known)]. known is the bank of live input
forms, not IDs and not forecasted words. Use the same bank for all slots. A first
forecast is never inserted, even if it is absent. Never charge for a skipped call.

Order and meanings (left=read(f), right=read(x), outer=read(g)):

* G1, E1: block["G"], block["E"] applied to (left,right), respectively.
* P1, X1: models.get(f,{}).get("learner"), same with guard=None if present
  (else None) on right alone.
* G2, E2: the same respective G and E, now on (outer,their respective first word).
* P2, X2: models.get(g,{}).get("learner") and its guard-free copy, respectively on
  their own P1 and X1 word alone. For each of G2/E2/P2/X2 only, if its own first
  slot did not return a word, put ["blocked",None,False] and do not call project
  (even if that second program is also absent). Otherwise project as specified,
  even if the first word was known or second program absent.
* SKIP, HEAD: G on (outer,right), G on (outer,left), respectively. Always call project.
  These two bypasses are syntax controls, not executed questions.

For all ten labels, including blocked slots, version[label] is checksum([program["code"],
program.get("guard")]) if program else None. Sign the map once as checksum(version).
First key = _prefix(left,9)+"/"+_prefix(right,5). Second key is
_prefix(outer,9)+"/"+_prefix(first G word,5) if G1 available else None.
A scope field for a key is [key,_role(block["seed"],key),_bucket(block["tables"],key)],
or None for a missing key. Return exactly dict(cut=block["cut"], versions=checksum(version),
readings={label:triple,...}, first=first_scope, second=second_scope).
No use of the steps after this call; no decomposition of a program other than taking
the guard-free copy specified. The outer caller handles accounting of canonical bytes
and signing this dict in a full pre-result event as pre["twice"].

## P, fkc131/twice_log.py only

Standard library only. Export audit(seed,boundary,pages,events,cuts,shapes,names).
The outer reader has checked D's source, chronology, original receipts, routes,
cuts and domain_log. Use the event and charging structure of FKC-130. All charging
keys that begin "twice_" are exactly twice_<label>_calls and twice_<label>_weight
(zero keys may be omitted). Preserve every eligible trace including rowless stops;
require "twice" dict iff eligible, key omitted otherwise. Require the exact above
set of fields, including bool flags. Cross-check the signed pre (compact sorted
ASCII JSON, no LF, SHA-256), event index events[(t,ep,step)], period, chronology,
cut, bank bound on f,x,g, live absence by first occurrence of digest in names against
pre["bank"], opening, versions, statuses and per-page charges from observation
records. Read current models as cuts[cut]["procedures"].get(str(f),{}).get("learner")
etc; pages at cut+1 contain the whole domain block. See FKC-130 domain_log for
reading conventions and constructor prefixes. No reselecting, projecting, refitting,
calling an interpreter, or deriving a prediction for an unobserved outcome.

For each first key require the true exact prefix, role and bucket. If G1 available,
second scope is mandatory: verify outer prefix, signed right prefix of at most five
valid tokens, role and bucket. When G1 matches the observed physical output digest
and answer ID is present, also verify second scope's right prefix on the real syntax.
Never reconstruct missing prospective words. For first scopes in Z, verify G1/E1/P1/X1
against the actual pre.domain G/E/P/X [state,digest] entries. Enforce that equal codes
on equal operands (in particular G==E, or identical guard-free P and X) give equal
readings, and that the corresponding second readings agree when they have equal inputs
and identical programs. Do not confuse an absent or outside P with an emitted error.
No requirement to predict whether distinct guards or programs give coincident words.
Use only observed states, not a reconstruction of an unmeasured menu.

Return a chronological list, one dict per eligible contact, exactly
dict(at=[t,ep,step], cut=cut, pair=[f,x], g=g, seal=m["seal"],
readings=note["readings"], first=note["first"], second=note["second"],
versions=note["versions"]). No aggregates or scientific scoring in this module.
Malformed evidence raises. Do not alter inputs. Preserve the single original-log pass.

## Boundaries

Only fabricated in-memory tests, one individually authorized session per worker after
its source hash is frozen, no actor, no files except your assigned implementation, no
Git, no real input. Public code contract, no helper imports from prior stages or external
packages. Registration and exact private restoration required before mature observations.
