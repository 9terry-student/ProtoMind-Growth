# FKC-036 Execution State & Compute Ledger

- **Updated:** `2026-12-09 02:08 KST`
- **Current stage:** Confirmatory run (`scale=1.0`, `n=7`), `fkc036.verify` (`exit 0`, `CLEAN_EXACT`), prior-phase regressions (`fkc035`–`fkc028` + `pytest fkc002`), independent blind review (`PASS_WITH_DISCLOSURES`, `0` CRITICAL, `0` MAJOR), and 4 documentation files **COMPLETE**. Proceeding directly to final preservation (commit, GitHub push, Google Drive mirror, Drive API checksum upload & re-read verification) under standing user authorization.
- **Active branch:** `research/protomind-fkc-036-autonomous-expansion-core`
- **Compute mode:** `CPU_ONLY_ZERO_GRADIENT` (`0` GPU hours, `0` gradients, `0` paid cloud compute)

---

## 1. Prior Phase `FKC-035` Verified Preservation Record (Frozen, Unmodified)

| Artifact / Destination | Exact Identifier / Hash | Verification Status |
|---|---|---|
| GitHub branch & final commit | `research/protomind-fkc-035-autonomous-knowledge-expansion` @ `83cbeb85bec653955a47a689f8d2f8d0055d8931` | Verified intact (`git diff` empty across `fkc001..fkc035`) |
| `FKC-035` frozen code / reg commits | `6a26484f81026562682ab2de8e952c994f858476` / `b0355e7b616db162aaafd2710e4fdf18407834db` | Verified intact |
| `fkc035/results/run.zip` SHA-256 | `3d87019c1ea3f6f0229a51a86d16c52b695065936630e3f3f9e89b1e9d6cf37b` (`143,663` B) | Verified before & after `E1` re-audit |
| `fkc035/results/summary.json` SHA-256 | `1111de5e14186f90f36e8762424bbc3bbf67bd8c0ccf29ba0e4f753bcec4b8df` (`17,338` B) | Verified intact |
| `fkc035.verify` status | `exit 1` solely on preserved `M1` (`E3c simplification semantic failures: 2`) | Preserved unmodified; resolved separately in `FKC-036` `E1` |
| Google Drive local mirror | `G:\내 드라이브\ProtoMind-Archive\protomind_fkc_035_83cbeb8` (`fkc035_83cbeb8_full.zip`, `216,107` B, `20` members, SHA-256 `33e86a24a892c75fd53b7b1f34febe76d066b2e96d2f893b8a6d6cdd53b02b57`) | `22/22` files + `20/20` zip members verified |
| Google Drive API checksum file | `FKC-035_FINAL_83cbeb8_SHA256SUMS.txt` — ID `16qdqXLNEtURtK_U928dz3-tBhnRqLlQn` (`qazwdx2929@gmail.com`) | Re-read verbatim via Drive API |

---

## 2. `FKC-036` Commit & Provenance Chain

| Milestone | Commit SHA | Clean? | Notes |
|---|---|---|---|
| Parent (`FKC-035` final) | `83cbeb85bec653955a47a689f8d2f8d0055d8931` | Yes | Unmodified |
| Prospective registration | `ae55d5067530dba17d7454c24b12a5113221e1a5` | Yes | `fkc036/{.gitattributes,__init__.py,AGENTS.md}`, `registry/E{1,2,3}_*.json`, `REGISTRATION_SHA256SUMS` |
| Frozen implementation | `e4e2bc552078715b39c04dbb1981912ba2929449` | Yes | `protomind_core/{.gitattributes,__init__.py,__main__.py,sk_engine.py,verifier.py,core.py}`, `fkc036/{run,verify}.py` (`5,141` ins) |
| Final results + docs commit | *(this commit)* | Tracked | `fkc036/results/{run.zip,summary.json,SHA256SUMS}`, `{RESULTS,REVIEW_RECORD,EXECUTION_STATE,RESUME_HANDOFF}.md` |

### Locked Registry SHA-256 (`ae55d50`)
- `fkc036/registry/REGISTRATION_SHA256SUMS`: `45762214cade65a4f48fc88a2cd61ba3d947c4a489a08ee9ab28f7351299ba80`
- `fkc036/registry/E1_RELIABLE_VERIFICATION.json`: `119b6dfbafdc873268d0fe5f88745be053cf1139260a5c955f501cbd07d1b47d`
- `fkc036/registry/E2_PROTOMIND_CORE_V1.json`: `62656a1c5a326dd7cd83bb183187b4d0a05c46294a18b50c00a3ec049d258c5f`
- `fkc036/registry/E3_IPC_REFERENCE.json`: `6adc1f4fa35f280da0197a5274c33573017bc0c8dbb508e9ed340ed731910213`

### Frozen Source SHA-256 (`e4e2bc5`)
- `protomind_core/__init__.py`: `9ba1770132516d37fbfa50230fd356a48ebbbc5653868888d14b94f9cd54100b`
- `protomind_core/__main__.py`: `0435860775772868479329cfb4c950c14f128cb6063d79b8557ceeb1d5118b55`
- `protomind_core/sk_engine.py`: `4782b82659c4c1f8551653f32489efcb2eba54ec311ce3a301355d5c1274deb0`
- `protomind_core/verifier.py`: `ef410e175a1c8a56c28b08dbb00d697e79c6d7b500eef76b4c2a9d44f063097f`
- `protomind_core/core.py`: `02dca45849d2f8bb67863a30a0fad444a0573b622379ec537a42a045f11ccfb1`
- `fkc036/__init__.py`: `2f34ba103398609e1353a9e756f9ba23024fd558d96a528a941540b59b848f9d`
- `fkc036/run.py`: `0d7f353ccb445e371537009dd823b357084f364643b74cfd10640c851eee06ba`
- `fkc036/verify.py`: `40422909e7cd748766dc4bc8a0659d0850b818d5727bed56f93fd48dbbce7feb`

### Packaged Confirmatory Archive (`fkc036/results/`)
- `run.zip` (`109,051` B): `e4c76e6bbc584139d140b7e036cc41b305b426fc46356b6ad81023a29749a54d`
- `summary.json` (`12,511` B): `2febca0ae9e0ac415d122c8d990d9c3e48d7b361df806110cdd9964bcc377260`
- `SHA256SUMS`: verified against both files

---

## 3. CPU Execution & Failure Ledger (`FKC-036`)

| Step | Scope / Seeds | Wall Time | Exit | Outcome |
|---|---|---|---|---|
| Excluded-seed pilot (`fkc036-pilot`, seed `36001`) | E1 re-audit, E2 800k/600k arms, laws, solver H11–H17, E3 IPC (first launch without stall guard cancelled after `35m+`) | `~120s` valid run (`+2×420s` H11/H13 cap) | `0` | Discovered P1 cache saturation (`~2,219` allocs), `PRIM_ONLY_H15` baseline, non-degen law metric |
| Core CLI smoke (`python -m protomind_core`) | Seed `1`, `2` periods, `5k` allocs | `0.19s` | `0` | `14` tools promoted, `0` DAG errors |
| Direct diagnostic probe (`probe_core.py`) | AST isolation, battery, ckpt, `RawSK_{<=7}` (`20,134` trees), `FKC-035` re-audit | `6.67s` | `0` | Caught reversed `MP` pop order in `replay_ipc_rpn` (`35/1,141`) → fixed before freeze |
| Dual smoke + `--replay` #1 (`--scale 0.05`) | Pre-freeze, 2 runs + verify | `43s` | `1` | Caught single diff (`checkpoint_sha256` included `wall_sec`) → fixed before freeze |
| Dual smoke + `--replay` #2 (`--scale 0.05`) | Pre-freeze, 2 runs + verify | `44s` | `0` | **`PASS DIRTY_SMOKE_EXACT ... replay=EXACT_MATCH`** |
| **Confirmatory suite (`scale=1.0`) + verify** | `[36107..36187]` (`n=7`), clean `e4e2bc5` | **`308.6973s`** run + **`33.0s`** verify (`5m 42s` task) | **`0`** | **`PASS CLEAN_EXACT RFC8259_STRICT`**, `3 SUPPORTED / 3 NOT_SUPPORTED` |
| Prior-phase regression chain + stats extractor | `fkc036`..`fkc028.verify`, `pytest fkc002`, doc stats | `50s` | `0` (`fkc035`: `1`) | All intact; `fkc035` exits `1` only on preserved `M1` |
| Blind adversarial review (`fkc036-blind-review`) | Code/registry/hash audit, `12/12` p-values, `100k`-step M1 probe | `~12m` agent wall | done | **`PASS_WITH_DISCLOSURES`** (`0` CRITICAL, `0` MAJOR, `6` MINOR, `8` DISCLOSURE) |

*Failed/cancelled tool calls (zero wasted confirmatory reruns):*
- `2×` `pwsh.exe` 30s spawn timeout on Lead (`shell` commands containing PowerShell metacharacters `@'...'@`, `;`, `$`). Resolved permanently by using single direct `python -B -u <script.py>` invocations.
- `1×` cancelled worker `fkc036-core-probe` (`task_agent_mxew51hd_a`, hung `~27m` inside the `terminal` tool, zero CPU/repo changes). Resolved by cancelling and banning `terminal` in worker briefs.

---

## 4. Regression & Verification Matrix (All Executed Live)

| Verifier | Exit Code | Wall Time | Key Output |
|---|---|---|---|
| `python -B -u -m fkc036.verify fkc036/results` | **`0`** | `32.02s` | `PASS CLEAN_EXACT RFC8259_STRICT E1_reaudit=(1176,1812,3346,19+2/21) E2_dag=1072/0 E2_laws=3488/0(ks=0) E2_simp_struct=97/0(nf_unr=2,nf_ref=0) E3_ipc=588/0 verdicts=6/6 (3 SUPPORTED, 3 NOT_SUPPORTED)` |
| `python -B -u -m fkc035.verify fkc035/results` | `1` *(expected)* | `0.64s` | `FAIL: - E3c simplification semantic failures: 2` *(preserved M1)* |
| `python -B -u -m fkc034.verify` | **`0`** | `0.20s` | `FKC-034 VERIFY OK ... 10/10 independent verdicts match` |
| `python -B -u -m fkc033.verify` | **`0`** | `0.77s` | `FKC-033 VERIFY OK ... 10/10 independent verdicts match` |
| `python -B -u -m fkc032.verify` | **`0`** | `0.74s` | `FKC-032 VERIFY OK ... summary.json 100% exact match` |
| `python -B -u -m fkc031.verify` | **`0`** | `0.69s` | `FKC-031 VERIFY OK ... summary.json 100% exact match` |
| `python -B -u -m fkc030.verify` | **`0`** | `0.88s` | `FKC-030 VERIFY OK ... summary.json 100% exact match` |
| `python -B -u -m fkc029.verify` | **`0`** | `0.15s` | `FKC-029 VERIFY OK` |
| `python -B -u -m fkc028.verify` | **`0`** | `4.51s` | `27143 / 27161 / 27191` verified |
| `python -B -m pytest -q fkc002` | **`0`** | `7.42s` | `18 passed in 6.81s` |
