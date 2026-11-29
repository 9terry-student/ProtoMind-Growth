# SRPD V2 QUALIFY 후보 — Kaggle CPU 실행 방법

기준일: 2026-11-30 KST. 이 문서는 **QUALIFY**를 실행하는 방법만 다룬다. OFFICIAL(64환경)은 V2 패키지 안에서 하드 잠금되어 있고(`OFFICIAL_ENABLED = False`), 어떤 승인 파일로도 열리지 않는다.

> **실행 전에 반드시 읽을 것 — 예측된 Q2 HOLD 위험.** 로컬 사전 시험(LIVE_TORCH_EXECUTED(local))에서 Q2 I0이 실패했다. live 수준과 TAU 보관값(Colab에서 계산)의 차이가 최대 1.99e-8(W1, k2)로, 허용오차 1e-10을 넘는다. 같은 runtime 안의 마스킹 불변성(Q3·Q4)은 ≤1e-12로 통과했다. 따라서 이 차이는 runtime 간 수치 차이로 판단한다. Kaggle의 torch/BLAS/CPU가 TAU를 만든 Colab runtime과 다르면 Kaggle에서도 **Q2에서 QUALIFICATION_HOLD로 멈출 가능성이 높다.** 허용오차는 바꾸지 않았다. 실행할지는 최종 보고서 §13의 결정 사항을 읽고 정한다.

## 1. 준비물

| 파일 | 크기(bytes) | SHA-256 | 용도 |
|---|---|---|---|
| `SRPD_KAGGLE_CPU_QUALIFY_CANDIDATE_V2.ipynb` | 3,447,065 | `f5e850a11f5d064bcc916c87dfd353d3b5b4049cb91dba3701990fde023e0955` | Kaggle에서 여는 노트북(패키지 ZIP 내장) |
| `PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip` | 1,051,736,820 | `0c804b79adcb8c2dd7e6095084ea2c9a7e3724f8aaafbaeea88c8a80ec65d70e` | Dataset 파일 1 |
| `TAU_Z_1_RESULTS.zip` | 378,630,839 | `7817ee3e01bcbe847dbb0978e9b21e3e8cb5d77ac99a8c05cfd57962da76167a` | Dataset 파일 2 |
| `SRPD_QUALIFY_APPROVAL.json` | (발급 시 결정) | 발급 도구가 출력 | Dataset 파일 3 |
| `SRPD_MAKE_QUALIFY_APPROVAL.py` | 2,854 | `710023cbe877eb0f3e0f29090de058622e35403c49ffe16d5ca130d1c305fcb8` | 승인 파일 발급 도구(사용자 컴퓨터에서 실행) |

내장 패키지: `SRPD_EXECUTION_PACKAGE_V2.zip` SHA-256 `437f8bec223ac2318e5137450514e2d3a0a27794646eaea4dfc4c300723f6264`, package_sha256_of_files `85dc6240ca85848b119cd3a871b04f21779b5fdce1b01b4f1b8de19918fc95f2`.

R4-1 ZIP이 Kaggle 업로드 한도를 넘으면 바이트 조각 `PM_ASTRA_NEXT_REV4_R41_DEV_RESULTS.zip.part01`, `.part02` …로 올려도 된다. 노트북이 이름 순서대로 이어 붙이고, runner가 전체 SHA를 확인한다.

## 2. 승인 절차 (사용자만 한다)

1. 자신의 컴퓨터에서 승인 파일을 발급한다(Python 3 표준 라이브러리만 사용).

   ```powershell
   python SRPD_MAKE_QUALIFY_APPROVAL.py --approved-by "<이름>"
   ```

   `SRPD_QUALIFY_APPROVAL.json`과 `SRPD_ROOT_NONCE_KEEP_SECRET.txt`가 생기고, 승인 파일의 SHA-256이 출력된다.
2. `SRPD_ROOT_NONCE_KEEP_SECRET.txt`는 **아무 데도 올리지 않고** 바꾸지 않은 채 보관한다. nonce는 승인 파일 안에 SHA-256 commitment로만 들어간다. 다음 릴리스의 OFFICIAL 승인 때에만 공개한다.
3. `SRPD_QUALIFY_APPROVAL.json`을 Kaggle **비공개** Dataset에 올린다(R4-1 ZIP, TAU ZIP과 같은 Dataset이어도 된다).
4. 노트북 셀 1에서 다음 두 줄만 바꾼다.

   ```python
   STAGE = "QUALIFY"
   QUALIFY_APPROVAL_SHA256 = "<1번에서 출력된 SHA-256>"
   ```

승인 파일에는 approval="SRPD QUALIFY APPROVED", stage, runner_version, package_sha256_of_files, golden_replay="SR-GOLDEN-1 APPROVED", root_nonce_commitment_sha256가 들어간다. runner는 package digest와 runner 버전이 다르면 거부한다.

## 3. Kaggle 설정

- Notebook → Settings: **Accelerator None (CPU)**, **Internet off**, Persistence 끔.
- Add data → 위 Dataset 추가.
- `Run All`. 셀 순서: 설정 → 내장 패키지(SHA 확인) → 압축 해제·입력 탐색 → runner(별도 session, 감시 스레드가 5.5 h에 process group kill) → 결과 ZIP.
- 승인 SHA가 셀 1에 없으면(`None`), QUALIFY는 Dataset을 열지 않고 잠금 상태로 끝난다.
- 먼저 `STAGE = "VERIFY"`로 한 번 돌려도 된다. VERIFY는 패키지, fingerprint, 입력 크기·SHA, R4-1 source를 확인하고 모델은 실행하지 않는다. 입력이 없으면 `PACKAGE_VERIFIED_ONLY`로 끝난다.

## 4. QUALIFY가 하는 일 (실패하면 즉시 중단)

Q0 입력·동결 source(16개) → Q1 Golden v1.2 조립·이 runtime에서 재실행·이중 판정 → W1, W2 각각 Q2 I0(8개 모델 뷰, ≤1e-10) · Q3 I1(≤1e-12) · Q4 I2+구조 검사(≤1e-12) → Q5 관측 DEV 환경 1개/family를 LIVE store로 처음부터 끝까지 실행하고 verify_env 확인 → Q6 preflight 18개를 이 runtime에서 실행. 예산: 6 CPU-h, 5 h wall, 4 GiB RSS, 16 GiB 저장. 범위: 관측 DEV root 276001–276008, probe p < 32. 새 root, 새 probe, 훈련, optimizer.step은 모두 0이다.

## 5. 결과

- 위치: `/kaggle/working/SRPD_QUALIFY_<시각>/SRPD_QUALIFY_RESULTS.zip`과 `.sha256` (Output 탭에서 내려받는다). ledger.key, lock 파일, 입력 사본(이어 붙인 R4-1, Q6용 TAU 추출본 `tau_in/`)은 결과 ZIP에서 뺀다.
- 판정: `out/QUALIFICATION_RECORD.json`의 `body.status` = `QUALIFIED` 또는 `QUALIFICATION_HOLD`(+ `stopped_at`).
- **QUALIFIED여도 OFFICIAL은 열리지 않는다.** 결과 ZIP 독립 감사 → 다음 릴리스에서 OFFICIAL 승인(qualification_record_sha256, qualify_approval_sha256, root_nonce, independent_audit_reference, amd1_decision) 순서로 진행한다.

## 6. 실패하면 보낼 것

결과 ZIP 전체와 `.sha256`을 그대로 보낸다. 특히 다음 파일이 필요하다.
`out/RUN_RECORD.json`, `out/QUALIFICATION_RECORD.json`, `runner.log`, `out/QUALIFY_EXCEPTION.txt`(있을 때), `out/BUDGET_BREACH.json`(있을 때), `NOTEBOOK_TIMEOUT.txt`(있을 때).
