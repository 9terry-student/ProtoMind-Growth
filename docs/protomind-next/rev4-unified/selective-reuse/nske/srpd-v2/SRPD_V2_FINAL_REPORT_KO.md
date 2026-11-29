# PM-ASTRA Research 006 — SRPD V2 QUALIFY 후보 최종 보고서

기준일 2026-11-30 KST · 작성: Claude Code (이전 클라우드 세션의 SRPD_V2_WIP을 이어받음) · 대상 릴리스 `SRPD_FINAL_QUALIFY_V2`

> 15개 항목 구성은 이어받기 지시서의 "원 지시 §19 형식 15항목"을 따르려 했다. 그러나 §19 원문은 이 세션에 전달되지 않았다. 아래 항목 이름은 지시서 §0–§9의 요구에 맞춰 내가 다시 짠 것이다.

---

## 1. 판정 요약

| 항목 | 상태 |
|---|---|
| V2 패키지 | `SRPD_EXECUTION_PACKAGE_V2.zip` 99개 파일, ZIP SHA-256 `437f8bec223ac2318e5137450514e2d3a0a27794646eaea4dfc4c300723f6264`, package_sha256_of_files `85dc6240ca85848b119cd3a871b04f21779b5fdce1b01b4f1b8de19918fc95f2` — **IMPLEMENTED / FIXTURE_TESTED / ARCHIVE_LEVEL_EXECUTED** |
| 로컬 시험 | preflight **18/18 PASS**(415.8 s), V2 시험 **18/18 PASS**(174.1 s), 노트북 fixture 4/4 |
| 로컬 live torch 사전 시험 | **LIVE_TORCH_EXECUTED(local)**: Q3 I1·Q4 I2·Q5 live 환경은 W1·W2 모두 PASS. **Q2 I0은 W1·W2 모두 FAIL**(최대 1.99e-8 > 1e-10). 상세와 해석은 §10, 결정 사항은 §13 |
| Kaggle QUALIFY | **NOT_EXECUTED** · QUALIFY **NOT_APPROVED**(노트북 셀 1의 승인 SHA = None) |
| OFFICIAL | **LOCKED**(`OFFICIAL_ENABLED = False`, 어떤 승인으로도 열리지 않음) |
| 계승 판정 | 바뀌지 않음: SRPD_ENGINEERING_HOLD · CROSS_RUNTIME_HOLD · 64환경 NOT_APPROVED/NOT_EXECUTED · Golden v1.2 = Colab worker fingerprint `794c602d…` 한정 SINGLE_RUNTIME_QUALIFIED |

**로컬 통과는 Kaggle 자격이 아니다.** KAGGLE_QUALIFIED 등급을 받은 항목은 없다.

## 2. 범위·금지 사항 준수와 카운터

새 공식 root **0** · 64환경 실행 **0** · 새 probe **0**(모든 실행은 관측 DEV root 276001–276008, probe p < 32) · 독립 확인 집합 접근 **0** · 모델 훈련 **0** · optimizer.step **0** · 성공 기준·임계값 변경 **0** · AMD-1 공식 채택 **0** · 기존 판정 변경 **0** · OMEGA 통합 **0** · QUALIFY 전체 실행 **0** · Golden 재실행 **0**.
동결 파일 `deps/online2/sr_online2.py`는 바꾸지 않았다(N7은 SRPD 쪽 loader로 처리). 기존 Drive `SRPD_FINAL/`과 `SRPD_V2_WIP/`은 보존했다. GitHub의 기존 원장·실패 기록도 바꾸지 않았다.

## 3. 이어받기 확인

- **WIP 저장본**: `SRPD_V2_WIP/SHA256SUMS.txt` 7개 파일 모두 OK(패키지 ZIP `b2758917…`). bundle을 Linux git으로 clone했고(커밋 1 = V1, 커밋 2 = WIP), work tree는 WIP ZIP과 바이트 단위로 같았다. Windows git은 `core.autocrlf=true`로 줄바꿈을 바꾸므로 쓰지 않았다. `.git`은 패키지 트리 밖에 두었다(실행 트리는 rsync 사본).
- **V1 기준선**: Drive `SRPD_FINAL`의 V1 ZIP `af944d8d…`, Evidence manifest `09711231…`, V1 노트북 `1cfd59ec…` SHA를 다시 계산해 모두 일치했다. git 기준 커밋 트리 = V1 ZIP(82개 파일).
- **GitHub**: `research/protomind-next` HEAD = `e667ef98b9bea22137ae89e7912389030057e120`(2026-11-29T12:33:47Z). 그 뒤 커밋은 없다. 이 HEAD 위에 새 커밋 하나를 올린다(§15).
- **ChatGPT 감사 001 원문을 직접 읽고 대조**했다(이전 세션은 접근하지 못함). 요약본에 없던 요구 3건을 이번에 반영했다.
  1. "실제 live worker import는 아직 확인하지 않음" → world·oracle·selector·evaluator 각 프로세스가 종료할 때 자기 import 출처를 보고하게 했다. `verify_env`가 이를 무결성 flag `worker_import_origins_ok`로 요구한다. Q2의 import 검사도 live 모델 import 뒤로 옮겼다.
  2. "family/G/bin 점유와 빈·채점 불가 cell 보고", "PD-H4 고정 민감도와 후보·개수 분해", "family-balanced ratio = family 가중 분자/가중 분모" → `OCCUPANCY`, `family_balanced_ratio`(정의 문자열 포함), `candidate_breakdown`을 **보고 전용**으로 추가했다. 판정 코드는 바꾸지 않았다.
  3. "notebook join timeout이 프로세스를 끝내지 않는다" → 노트북 runner 셀에 감시 스레드를 두었다. 출력이 없어도 timeout이 되면 process group을 SIGKILL한다.
  나머지 요구(Q1 정확한 v1.2 경로, I0–I2 확대, 전체 checkpoint 검증, 원자적 root/shard, qualification 결합, fail-closed fingerprint, nonce, 예산 집행, VERIFY의 package-only 표시, AMD1 병기, Sham 보고, 누락 arm HOLD 우선)는 WIP에 구현되어 있었고, 코드와 시험(T01–T12, T14–T16)으로 확인했다.

## 4. 로컬 실행 환경 (검증 등급 주의)

Windows 11 + WSL2 Ubuntu(커널 6.18, glibc 2.43), CPU AMD Ryzen 9 5900HX(16 logical). 주 환경: Python 3.14.4, numpy 2.5.5, scipy 1.18.1, **torch 2.15.0+cpu**, cryptography 50.0.2(PyPI·pytorch.org에서 venv에 설치). 진단 환경: Colab Golden/TAU와 같은 소프트웨어 버전 Python 3.13.18, numpy 2.4.6, scipy 1.16.3, torch 2.14.1+cpu. 로컬 worker fingerprint identity `1a75dd2c…`. Kaggle·Colab runtime과 다르다. 이 컴퓨터의 결과는 어느 것도 runtime 자격이 아니다.

## 5. 입력 재검증 (이번 세션에서 SHA 재계산)

| 입력 | 크기 | SHA-256 | 결과 |
|---|---|---|---|
| `PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip` | 1,051,736,820 | `0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e` | **처음 계산, 일치**. source manifest `daadbf95…`, 28개 source SHA 일치 |
| `TAU_Z_1_RESULTS.zip`(원본 컨테이너) | 378,630,839 | `7817ee3e01bcbe847dbb0978e9b21e3e8cb5d77ac99a8c05cfd57962da76167a` | 일치, jobs 48개 |
| Golden v1.2 Colab overlay | — | validator `db87828c…`, runner `bf297db4…`, `src/SOURCE_MANIFEST.json` `daadbf95…` | 일치 |
| Golden v1.1 ZIP(Drive v1.1 노트북 셀 2, GitHub v1.2 Colab 노트북 셀 2) | 65,240 | `4e7df56005d5079fef013ac9bfa83a7230cf8c432ca43772ca80162f6b610022` | 두 노트북의 내장본과 패키지 사본이 같다 |
| FM_03 raw arrays ZIP | 24,242,097 | `4a216dce…` | mu 4개·reconstruct_mu(`654a757e…`)가 패키지 사본과 바이트 동일 |
| GR_08 ZIP → `tauz/compute_tauz.py` | — | `3709299e…` → `e72ac822…` | 패키지 사본과 동일 |
| A frozen state | 917 | `de6efcec…` | 패키지 사본과 동일 |

## 6. Golden v1.2 구성과 provenance (E01)

v1.2는 별도 ZIP이 아니다. 구성은 v1.1 ZIP(31 members) + `golden/validate.py` overlay(5969777… → db87828c…) + `golden/run_golden.py` overlay(81cb88c3… → bf297db4…, VERSION 한 줄만 다름) + `stage0a.verify` source 추출 + 기록된 인자 벡터다. `srpd_golden12.compose`가 바이트 고정으로 조립한다(31개 트리, 고정 상수 줄 TOL_IDENTITY 1e-12·TOL_REPLAY 1e-5·shape가 overlay 앞뒤로 동일한지 검사). 실제 Colab 결과에 외부 판정을 적용하면 Colab worker identity로는 **통과**, 다른 identity로는 **거부**된다. 근거: `SRPD_V2_GOLDEN12_PROVENANCE.json`, T01–T03. 대상 runtime에서 Golden을 다시 실행하는 일은 Kaggle QUALIFY Q1에서만 한다(**NOT_EXECUTED**).

## 7. 계승 결함 E01–E08 (WIP 구현을 설계와 대조)

| | 내용 | 확인 근거 | 등급 |
|---|---|---|---|
| E01 | Golden v1.2 정확한 경로·이중 판정 | T01–T03, provenance | FIXTURE_TESTED + ARCHIVE_LEVEL(실제 Colab 결과 판정) |
| E02 | I0 8개 뷰, I1 5종, I2 3종, 구조 검사 | T04(누출 5종 검출), T17(mock), **로컬 live** | LIVE_TORCH_EXECUTED(local) |
| E03 | fingerprint fail-closed | T07 | FIXTURE_TESTED |
| E04 | verify_env 전체 검증, 덮어쓰기 거부 | T12(변조 8종 검출), T13 | ARCHIVE_LEVEL_EXECUTED |
| E05 | create_once, flock, shard lock | T10(8 프로세스 동시, SIGKILL 뒤 해제) | FIXTURE_TESTED |
| E06 | BudgetGuard, launcher STOP·HOLD | T11(4종 kill), T15 | FIXTURE_TESTED |
| E07 | 완전성 gate, Sham 보조, UPDATE_VALUE_CLAIM, GR04/AMD1 | T14, P23 | ARCHIVE_LEVEL_EXECUTED(코드 경로만, 과학 결과 아님) |
| E08 | QUALIFICATION_RECORD 결합, 거부 9종 | T08, T09 | FIXTURE_TESTED |

## 8. 결함 목록 N1–N9

| | 발견 | 내용 | 수정 | 검증 |
|---|---|---|---|---|
| N1–N5 | 이전 세션 | (지시서 §5 그대로) | WIP에 반영 | preflight, T05·T06·T15 |
| N6 | 이전 세션 | `ledger_key` 상위 디렉터리 없음 | 반영 확인 | T13에서 새 디렉터리로 실행(실측) |
| **N7** | 이전 세션(T13), **이번에 수정** | SIGKILL이 ledger 줄 기록과 anchor 기록 사이에 들어오면 재개가 영구히 거부됨. 부분 줄도 같은 부류 | `srpd_recovery.py`: R1 부분 줄 절단(완전한 줄 수 = anchor.seq일 때만), R2 anchor 한 칸 전진(줄 수 = anchor.seq+1, 저장 hash 유효, prev = anchor head, seq 연속). anchor 없음은 genesis 1줄일 때만 (0, 0⁶⁴)로 본다. world journal·oracle log의 부분 줄도 절단한다. 매 복구는 적용 **전에** `tail_recovery.jsonl`에 fsync로 남기고, `verify_env`가 각 기록을 ledger의 seq/head와 checkpoint 개수에 묶어 확인한다. 그 밖의 불일치는 모두 그대로 거부한다(파일 불변) | T18 15개 경우, T13 31회 kill |
| **N8** | **이번 T13에서 실측** | stage_lock을 ledger에 쓴 뒤 world에 알리기 전에 죽으면, 재개 시 `requested stage differs from the authenticated world stage`로 영구 거부. 코드를 읽어 보니 seal 뒤 충돌도 두 번째 seal 기록이 생겨 verify_env를 영구히 통과하지 못함 | 재개 때 마지막 stage_lock의 인증 통지를 바이트 그대로 다시 보낸다(world는 같은 단계 재통지를 no-op 처리). world는 이미 seal했으면 같은 공개를 재응답하고 기록을 더하지 않는다. ledger에 test_sealed / evaluation이 있으면 재계산 값이 같은지 확인만 하고 다시 쓰지 않는다 | 수정 전 FAIL 원시 결과 보존(`history_t13/dev_t13`), 수정 후 T13 PASS |
| **N9** | **이번 로컬 torch 사전 시험에서 실측** | 패키지의 동결 R4-1 source(13개)만으로는 live 경로가 import 실패: `unified → stable_k1`, `eval_r41 → verify_unified`, `pm_astra_next.baselines → ref3`(함수 안 지연 import). **Kaggle QUALIFY도 Q2에서 ModuleNotFoundError로 멈췄을 결함이다.** mock 시험(T17)은 실제 모듈을 import하지 않아 잡지 못했다 | 세 파일을 R4-1 ZIP에서 manifest(daadbf95) SHA 확인 뒤 바이트 그대로 추가(13 → 16개). 대조 개수를 상수 `R41_SOURCE_FILES_IN_PACKAGE = 16`으로 두고 import 출처 검사 대상에 추가 | 로컬 live 경로 전 구간 실행, T16(실제 R4-1 ZIP 16/16) |
| 노트북 | 이번 노트북 fixture 시험 | 내가 넣은 감시 스레드 코드의 `\n` 이스케이프가 생성기 안에서 실제 줄바꿈으로 바뀌어 셀 4가 SyntaxError | 생성기 수정 후 재생성 | 노트북 fixture 4/4 |

## 9. 시험 결과 (최종 트리 = git `7ae42fd`, 패키지 `85dc6240…`, 원시 결과는 `SRPD_V2_TEST_RAW_RESULTS.zip`)

- **preflight 18/18 PASS**(415.8 s, ARCHIVE_LEVEL_EXECUTED, 관측 DEV, p<32, 패키지만으로 store 생성).
- **V2 시험 18/18 PASS**(174.1 s): T01–T12, T14–T17은 WIP와 같은 항목이다. T16은 이번에 실제 R4-1 ZIP으로도 확인했다(입력 SHA, source 16/16).
  - **T13**(SIGKILL 재개): kill 계획 3종(v0·v1·v2), 합계 **31회 SIGKILL**. 무작위 시점 kill과, frozen `Ledger._append` 안 N7 창(줄 fsync 뒤·anchor 전)에서의 kill을 섞었다. 대상은 genesis, commit, fact, DECISION/TEST stage_lock, test_sealed, evaluation이다. 찢어진 줄 주입은 ledger 마지막 미고정 기록, world journal, oracle log에 했다. 복구 기록: R2 16, R1 ledger 9, R1 journal 4, R1 oracle 4, 빈 ledger 제거 1. 세 변형 모두 verify_env 통과, token 96개 중복 없음, **rows·frozen·Sham이 충돌 없는 기준 실행과 동일**, 검증된 checkpoint 재사용. commit 직전 충돌 3회 → 재발급 3회, 결과 동일.
  - **T18**(복구 규칙): 허용 4종은 복구되고, 금지 11종(anchor 두 칸 뒤, anchor 앞섬, 지연+부분 줄 동시, hash 불일치, prev 불일치, seq 불일치, 중간 기록 수정, anchor 손상, 여러 기록인데 anchor 없음 등)은 **파일을 건드리지 않은 채 계속 거부**된다.
- **노트북 fixture 4/4**: VERIFY(입력 포함) → `VERIFIED_PACKAGE_AND_INPUTS`, 승인 SHA 없는 QUALIFY → Dataset을 열지 않고 `NOT_APPROVED`, 다른 패키지에 묶인 승인 → 입력을 읽기 전에 거부, SHA는 있지만 파일 없음 → 중단. 결과 ZIP의 `.sha256` 모두 일치.

## 10. 로컬 live torch 사전 시험 (LIVE_TORCH_EXECUTED(local), Kaggle 자격 아님)

runner의 실제 Q2–Q5 코드(`live_qualification`, QUALIFY와 같은 함수)를 관측 DEV 276001, p<32에서 실행했다. Q1(Golden)과 Q6는 실행하지 않았다. 진단 계속 모드: 실패를 기록한 뒤에도 남은 검사를 실행하며, QUALIFY라면 첫 실패(Q2_I0_W1)에서 멈춘다.

| 검사 | W1 | W2 | 허용오차 |
|---|---|---|---|
| Q2 I0 (live 마스킹 node 수준 vs TAU 보관값, 8개 모델 뷰) | **FAIL**: 대각 5.05e-9, 최대 1.99e-8(k2), 통과 0/8 | **FAIL**: 대각 1.50e-10, 최대 1.22e-8(mix), 통과 4/8 | ≤ 1e-10 |
| 후보별 최대 | mix 3.96e-9 · **k1 1.2e-14** · k2 1.99e-8 | mix 1.22e-8 · **k1 2.1e-14** · k2 2.76e-9 | |
| Q3 I1 (다른 probe/law noise, singleton vs batch, 순열, adapter = store 빌더) | PASS, 최대 1.3e-15 | PASS, 최대 5.8e-16 | ≤ 1e-12 |
| Q4 I2 (이후 prefix 교체, 이후 outcome, masked 칸 noise) + 구조 검사 | PASS, 0.0 | PASS, 0.0 | ≤ 1e-12 |
| Q5 live 환경(1,536 episode, LIVE store) | PASS: verify_env, 7개 정책 채점, Shadow 전부 유보, TEST 상태 불변, TEST update 거부, oracle 접근 = 발급, seal 뒤 평가, G별 UPDATE 256행 | PASS(같은 항목) | |

**해석 (판정을 바꾸지 않음).**
(1) 같은 runtime 안에서는 masked 칸·이후 prefix·이후 outcome이 수준값에 영향을 주지 않는다(Q3·Q4 ≤1.3e-15). 따라서 I0 차이는 masking 누출이 아니라 **runtime 간 수치 차이**다.
(2) Colab과 같은 소프트웨어 버전(Python 3.13.18, numpy 2.4.6, scipy 1.16.3, torch 2.14.1)으로 다시 계산해도 최대값이 **비트 단위로 같다**(W1 1.985092561163082e-8, W2 1.220726342232581e-8). 소프트웨어 버전은 원인이 아니며, CPU(이 컴퓨터 AMD Zen3 vs TAU를 만든 Colab Xeon family 6 model 79)의 수치 경로 차이가 가장 유력하다.
(3) 기존 기록과 일치한다: CROSS_RUNTIME_HOLD(1e−8). 이전 Kaggle R4-connection 1.2는 **K1 대각만** 보관값과 비교했다(maxabs 0). mix·k2를 Kaggle에서 보관값과 비교한 기록은 없다.
(4) Q5 B 결정 상태 등 환경 출력은 관측 DEV p<32의 공학 점검이고 **과학적 결과가 아니다**.

측정값으로 한 OFFICIAL 비용 **예측**(측정이 아님, 로컬 CPU 기준, 선형 확대): 9.0 CPU-h(한도 24), 4 worker에서 wall 2.3 h(한도 6). store 수준 계산 ≈ 81–83 s/family(8개 모델, P=32), 환경 실행 ≈ 35–55 CPU-s/1,536 episode. Kaggle CPU는 더 느릴 수 있다.

## 11. 패키지·노트북·승인 도구

| 파일 | bytes | SHA-256 |
|---|---|---|
| `SRPD_EXECUTION_PACKAGE_V2.zip` (99 files, timestamp 고정 재현 빌드) | 2,378,735 | `437f8bec223ac2318e5137450514e2d3a0a27794646eaea4dfc4c300723f6264` |
| package_sha256_of_files | — | `85dc6240ca85848b119cd3a871b04f21779b5fdce1b01b4f1b8de19918fc95f2` (supersedes V1 `94714d75…`) |
| `SRPD_KAGGLE_CPU_QUALIFY_CANDIDATE_V2.ipynb` (패키지 내장, 셀 1 잠금) | 3,447,065 | `f5e850a11f5d064bcc916c87dfd353d3b5b4049cb91dba3701990fde023e0955` |
| `SRPD_MAKE_QUALIFY_APPROVAL.py` (placeholder 3개 채움) | 2,854 | `710023cbe877eb0f3e0f29090de058622e35403c49ffe16d5ca130d1c305fcb8` |

V1 81개 + 추가 18개 = 99개다. 추가분: deps/golden12 3, deps/tauz 1, data/archive_mu 5, srpd 신규 6(golden12, runtime, live_checks, launch, v2_tests, **recovery**), deps/src 3(**N9**).

## 12. Kaggle 실행과 제출물 (상세: `SRPD_V2_RUN_INSTRUCTIONS_KO.md`)

- 설정: Accelerator **None (CPU)**, Internet **off**.
- Dataset 파일 3개: R4-1 ZIP(`0c804b79…`, 1,051,736,820 B, `.partNN` 조각 가능), TAU ZIP(`7817ee3e…`, 378,630,839 B), `SRPD_QUALIFY_APPROVAL.json`.
- 승인 절차: 사용자가 `python SRPD_MAKE_QUALIFY_APPROVAL.py --approved-by "<이름>"` 실행 → nonce 파일은 비밀 보관 → 승인 JSON만 Dataset에 올림 → 출력된 SHA를 셀 1 `QUALIFY_APPROVAL_SHA256`에 붙여넣고 `STAGE = "QUALIFY"`.
- 결과: `/kaggle/working/SRPD_QUALIFY_<시각>/SRPD_QUALIFY_RESULTS.zip` + `.sha256`.
- 실패 시 보낼 것: `RUN_RECORD.json`, `QUALIFICATION_RECORD.json`, `runner.log`, `QUALIFY_EXCEPTION.txt`(+ 있으면 `BUDGET_BREACH.json`, `NOTEBOOK_TIMEOUT.txt`). 결과 ZIP 전체를 그대로 보내는 편이 가장 좋다.
- OFFICIAL은 QUALIFY 독립 감사 뒤 다음 릴리스에서 연다. 그때 필요한 승인 필드: qualification_record_sha256, qualify_approval_sha256, root_nonce, independent_audit_reference, amd1_decision.

## 13. 사용자 결정이 필요한 사항

1. **Q2 I0 위험을 안고 QUALIFY를 실행할지.** 로컬에서 I0은 1e-10을 넘었고, Kaggle CPU가 Colab TAU CPU와 다르면 Kaggle에서도 Q2에서 `QUALIFICATION_HOLD`로 멈출 가능성이 높다. 내 권고: **기준을 바꾸지 않고 그대로 실행한다.** 이유는 셋이다. (a) Kaggle 결과를 보기 전에 허용오차를 바꾸면 기준 변경이 된다. (b) 실패해도 Q1 Golden(Colab에서 약 13분)과 Q2(수 분)까지만 돌고 멈추는 관측 DEV 작업이라 비용이 작다. (c) Kaggle의 실제 I0 수치가 다음 결정(예: TAU 수준을 Kaggle runtime에서 다시 보관할지, runtime 간 I0 규칙을 사전 등록할지)의 근거가 된다. 그 결정은 내가 하지 않았고, 하지 않는다.
2. **AMD-1 채택 여부**(OFFICIAL 전에, 결과를 보기 전에). V2는 GR04를 binding으로 두고 AMD1을 민감도로 함께 계산한다.
3. OFFICIAL 승인 시 nonce 공개. 남는 한계: nonce 보유자가 QUALIFY를 다시 돌려 root grinding을 시도할 수 있다. commit-reveal은 사후 변경을 막을 뿐 이 동기까지 없애지는 못한다. QUALIFY 기록의 독립 감사와 승인 1회 원칙으로 관리해야 한다.

## 14. 남은 한계와 위험

- **runtime 간 수치 차이**(§10)가 V2의 가장 큰 미해결 위험이다. Q2뿐 아니라, 64환경 OFFICIAL의 live store가 TAU τ_z(Colab 수준값으로 계산)를 쓰는 점에도 같은 질문이 남는다. τ_z는 동결 값이라 바꾸지 않았다.
- ledger anchor는 MAC이 아니다. 쓰기 권한이 있는 공격자는 anchor와 마지막 기록을 함께 조작할 수 있고, 이는 V1부터 같다. N7 복구는 이 위협 모형을 넓히지 않는다. 미고정 기록 1개는 저장 hash·prev·seq를 만족해야 하고, fact는 Ed25519, commit은 재예측 일치, 전체는 verify_env를 따로 통과해야 한다.
- ZIP 바이트 재현성은 timestamp를 고정해도 zlib 구현에 따라 달라질 수 있다. package_sha256_of_files(파일별 SHA)는 환경과 무관하다.
- 비용은 예측이다. 로컬 CPU 측정을 선형으로 확대한 값이다.
- Q5·T14의 분류·결정 값은 관측 DEV 4개 또는 1개 환경의 코드 경로 시험이며, 어떤 과학적 결론에도 쓰지 않는다.
- WIP의 V2 시험 원시 결과(16/17, T13 N7 FAIL)는 `SRPD_V2_WIP/`에 그대로 보존했다. 이번 최종 결과가 이를 대체하지만 지우지는 않았다.

## 15. 산출물 위치

Drive `…/Research_006_NSKE_SR_Prospective/SRPD_FINAL_QUALIFY_V2/` (기존 `SRPD_FINAL/`, `SRPD_V2_WIP/` 보존) — 파일별 SHA·크기·출처·검증 등급은 `SRPD_V2_EVIDENCE_MANIFEST.json`과 `SHA256SUMS.txt`에 있다.
`SRPD_EXECUTION_PACKAGE_V2.zip` · `SRPD_KAGGLE_CPU_QUALIFY_CANDIDATE_V2.ipynb` · `SRPD_MAKE_QUALIFY_APPROVAL.py` · `SRPD_V2_FINAL_REPORT_KO.md`(이 문서) · `SRPD_V2_CHANGE_CONTRACT_KO.md` · `SRPD_V2_RUN_INSTRUCTIONS_KO.md` · `SRPD_V2_GOLDEN12_PROVENANCE.json` · `SRPD_V1_TO_V2_SOURCE.diff` · `SRPD_V2_TEST_RAW_RESULTS.zip` · `SRPD_V2_DEV_TOOLS.zip`(패키지 밖 개발 도구) · `SRPD_V2_HISTORY.bundle`(git: V1 → WIP → N7/N8 → N9) · `SRPD_V2_EVIDENCE_MANIFEST.json` · `SHA256SUMS.txt`.
GitHub `research/protomind-next`, `docs/protomind-next/rev4-unified/selective-reuse/nske/srpd-v2/`(부모 커밋 e667ef98).
