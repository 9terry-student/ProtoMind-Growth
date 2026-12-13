# Re-entry and evidence · FKC-102

**Disposition:** 18/18 originals present. 16/18 mandatory reconstructions completed; 92101 W and M halted before writing summary/trace files, J completed. Five coupled reports, no sixth valid coupled report. All six group verdicts INCOMPLETE. No promotion. No claim that an independent nonvoting inspection fills the gap.

## Ancestry and authenticity

| Boundary | Exact identity |
|---|---|
| Prior independently restored J/P176 source | `0b934f5f001b516b47b25449eb69ddbdceb6c4f2` |
| Opening | `dcf149992768cce47e4da0ec75a16a24dd2849f2` |
| Pilot actor freeze | `838e80bc94894f16e5991f159bffa374b485f691` |
| Before mature lock | `ca2e157c1b0d677b179804dbb78e3ca580589c89` |
| Locked design | `680aa76d9fd94906a65e3265f652f6f581f60abe` |
| Locked tree | `a00e4f669b6b0eb98531f397bb4af5e401e2e260` |
| CONFIRMATORY.json, SHA-256 | `7a67fb5ddc395fedd1426b5883d425d7b56ecdc6baf1e47bc00a5bc05134fb49` |
| SCOPE.md, SHA-256 | `fe1e9681d55ef965e57f78c421da4d1bc461155f4c72bcb497758c6839804437` |
| Immutable protomind_core tree | `dd1e3f572f408dff9a76d6fb5723de435820b9b5` |
| Private pre-acquisition restore receipt SHA-256 | `0d28b44a8438535282b7ca08bbdd16628f6df4b8023c73fe2b28cfe1e0a0d5e8` |

The two-file private gate was read back at 2026-12-12 23:49:17.536 UTC. The independently returned 5,421,671-byte lock bundle was validated by 23:50:21.427 UTC, before the first confirmatory actor. All 217 source pins and 70 locked stage files matched. These preparations are not outcomes.

Use the final immutable child of that lock named by the external verified-resume receipt for `research/protomind-fkc-102-law-guided-inquiry`, **not** the old source checkout at the registration. Restore the ordinary incremental bundle on the exact certified 101 base. Compare commit, immediate parent, tree, Git object identities and receipt; no source alternate is required in a restored repository. At the repository root, run `sha256sum -c fkc102/SHA256SUMS.txt` for the phase manifest (the manifest itself is bound by Git and the separate receipt). The earlier source branch remains an unchanged reference. No public push, merge or pull request is part of this phase.

## Reading an archive without running an actor

Use the fixed CPython/zlib settings in registry/STORAGE.md and pack.py. The outer .zip is an ordered index and one bounded checksummed frame; the logical ZIP and each member have separate digests. Never use the short stage name as a hash. Example, from a verified final checkout:

```python
from pathlib import Path
import io, json, zipfile
from fkc102 import pack

base = Path("fkc102/results")
cohort = "confirmatory"
for original in json.loads((base / (cohort + "_archive_receipts.json")).read_bytes()):
    s, = original["seeds"]
    for kind, card in (("raw", original), ("proof", original["proof_receipt"])):
        enc = (base / card["name"]).read_bytes()
        arms = "J" if (s, kind) == (92101, "proof") else "WMJ"
        logical = pack.restore(enc, {k: card[k] for k in ("bytes", "sha256")},
                               kind, cohort, s, arms)
        assert pack.card(logical) == card["logical_zip"]
        with zipfile.ZipFile(io.BytesIO(logical)) as z:
            assert z.namelist() == pack.names(kind, cohort, s, arms)
            assert {k: pack.hashof(z.read(k)) for k in z.namelist()} == card["members"]
            if kind == "proof":
                report = json.loads(z.read(f"{cohort}-reports/{s}.json"))
                assert report["status"] == ("INCOMPLETE" if s == 92101 else "PASSED")
```

The original member `<seed>/<arm>.json.gz` contains the full final state, actual inquiry and ordered review histories. Consult `results/confirmatory_resource_and_scope.json`: all_original_boundaries covers the original material; all_verified_boundaries covers the five coupled histories only. 92101/J has a separate successful reconstruction and no coupled grade. The 92101 exception report and redacted stops are not aliases for missing traces. See exceptions/OBSERVER.md for their provenance. Interpretation checks under retrospective are explicitly exploratory, limited to completed histories. No diagnostic process is part of the actor.

## Continuation constraints

Preserve W/P184 as the prospective research witness, including its limits. Of these, 92113, 92123, 92131, 92143 and 92153 have authenticated W histories with coupled checks. Keep all control and interrupted trajectories; **do not silently promote 92101/W or M as a verified resume boundary**, replace the interrupted history with a favorable control, or change the original six-history result. The last common prior verified upstream boundary is the registered FKC-101 J/P176 record; restoration of that boundary does not authorize repeating the experiments already acquired. Any future design must first choose its source population prospectively, state any attrition, control the observer issue independently, respect the four-period schedule and separately demonstrate storage and restoration headroom. The next question is conditional on the findings, not on incrementing a phase number. Stable Core, all earlier histories, pure S/K and the no-fusion and publication boundaries remain unchanged.
