# 09 — Handoff & Preservation Manifest

본 문서는 `NOUS-ARCHITECTURE-PRERESEARCH-002` (Antigravity Neon 독립 수행)의 재현·인계·검증을 위한 모든 저장 위치, 커밋, 해시, 실행 상태 및 권한 경계를 고정한다.

---

## 1. 저장소·브랜치·Drive·로컬 경로

| 자산 | 위치 / 식별자 | 상태 |
|---|---|---|
| **독립 Git 브랜치** | `research/nous-jepa-architecture-preresearch-002-neon` (`https://github.com/9terry-student/ProtoMind-Growth.git`) | 독립 분기, 공식 브랜치 미병합 |
| **기준 커밋 (Base)** | `2b0ab30a42daeb6bb2f62ea5f2320f2077abbf83` (`research/nous-jepa-f012-generative-learning` 완료 기준선; R013 작업 트리와 완전 격리) | 동결 기준선 |
| **로컬 독립 작업 공간** | `C:\Users\Home1\NOUS_ARCHITECTURE_PRERESEARCH_002_NEON\repo\preresearch_002_neon\` | 독립 유지 |
| **Google Drive 보존 폴더** | `ARCHITECTURE_PRERESEARCH_002_NEON` (`ID: 1aXuMj_1VLoL8Z5INKQTEhwElk2tdaD1j`, 상위 `1sw7zjAhl20UvIJ8Bs4uDtTaSG2pQish6`) | 문서·코드·등록부·원시 결과 동기화 |

---

## 2. 산출물 디렉터리 구조

`preresearch_002_neon/` 아래에 다음 파일들이 자족적으로 보존된다.

- `docs/`
  - `00_EXECUTIVE_SUMMARY_KO.md`
  - `01_RESEARCH_GENEALOGY_AND_ASSET_ANALYSIS_KO.md`
  - `02_FUNDAMENTAL_MATHEMATICAL_PROBLEMS_KO.md`
  - `03_NEW_MATHEMATICAL_PRINCIPLES_KO.md`
  - `04_UNIFIED_ARCHITECTURE_NOUS_QOL_KO.md`
  - `05_KNOWLEDGE_ORGANISATION_AND_FALSIFICATION_KO.md`
  - `06_PROTOTYPE_AND_NUMERICAL_EVIDENCE_KO.md`
  - `07_COMPARISON_WITH_OPUS_ARCHITECTURE_KO.md`
  - `08_NEXT_DEVELOPMENT_PLAN_KO.md`
  - `09_HANDOFF_KO.md`
- `code/`
  - `qol/__init__.py`
  - `qol/hss_kse.py` (유한 표본 `HSS-KSE` + 비보정 SBL 대조)
  - `qol/factorize.py` (Ho-Kalman + 결합 행동 소인수분해 + 스키마 다양체 유도)
  - `qol/quotient_bilinear.py` (좌표 불변 행동 거리 + 쌍선형 잔차 확장 + `TLX` 법칙→목적 컴파일)
  - `qol/lakatos_dag.py` (4종 간선 라카토슈 DAG + Anytime-Valid E-과정 + 역방향 귀인)
  - `qol/dual_inquiry.py` (NSKE LOO 잡음 바닥 제거 이중 불확실성 능동 탐구)
  - `run_qol_dev_experiments.py` (`P0 + E1–E6` 독립 DEV 검증 하네스)
  - `run_e2b_quantized_factor_ablation.py` (`E2b` 양자화 소인수분해 대조 하네스)
- `registry/`
  - `SEED_COLLISION_CHECK_PR002.json` (866 파일 스캔, 충돌 0, `PASS`)
  - `SEED_ALLOCATION_PR002.json` (독립 DEV 범위 `861001–863999`)
  - `GRADIENT_PATH_REGISTRATION_PR002.json` (`REGISTERED_NOT_APPROVED_NOT_RUN`, `optimizer_steps_executed: 0`)
  - `INDEPENDENT_PRECOMMITMENT_PR002.json` (PR001/R013 열람 전 독립 설계·가설 사전 고정 기록)
  - `PR002_EXECUTION_STATE.json` (최종 실행 상태·해시 매니페스트)
- `results/`
  - `qol_dev_results.json` (`P0 + E1–E6` 전체 원시 수치·CI·코드 해시)
  - `qol_e2b_quantized_factor_results.json` (`E2b` 전체 원시 수치·CI)

---

## 3. 재현 명령어 (단일 스레드 CPU, ~25초)

```powershell
cd C:\Users\Home1\NOUS_ARCHITECTURE_PRERESEARCH_002_NEON\repo\preresearch_002_neon
$env:OMP_NUM_THREADS="1"; $env:OPENBLAS_NUM_THREADS="1"; $env:MKL_NUM_THREADS="1"
python code\run_qol_dev_experiments.py
python code\run_e2b_quantized_factor_ablation.py
```

- 검증 환경: Windows, Python `3.13.2`, NumPy `2.5.3`, SciPy `1.18.1`, AMD Ryzen 9 5900HX (단일 스레드 강제).
- 총 CPU 소비: `25.09 CPU-s` (`0.00697 CPU-h` / 상한 `4.0 CPU-h`).

---

## 4. 권한·경계 감사 및 남은 과제

- **권한 준수 확인**:
  - 기존 권한 문서·연구 헌장(P01–P18)·보호 시드·공식 브랜치·공식 모델 변경: **0건**.
  - R013(`NOUS_R013`) 코드·작업 공간·등록부·실행 결과 변경: **0건** (독립 설계·검증 완료 후 읽기 전용 비교만 수행).
  - 신규 gradient 학습 실행: **0회** (`optimizer.step = 0`, 별도 승인 대기 등록만 수행).
  - 공식 확증 실험 및 R014 개시: **미실행** (범위 외).
- **다음 세션 인계 시 즉시 확인할 사항**:
  1. 병렬 실행 중인 R013(`FOUNDATION-013`)의 최종 판정을 확인하여 `08_NEXT_DEVELOPMENT_PLAN_KO.md` §1의 시나리오 A/B/C 중 해당 분기를 확정한다.
  2. 사용자 승인 하에 `NOUS-QOL-1` 다채널 폐루프 개발(Stage 1–4, 닫힌형 ≤ 24 CPU-h)을 착수한다.
  3. 선택적 gradient 경로(`NOUS-QOL-Residual-Bilevel-Encoder`)는 반드시 별도 승인 절차를 거친 뒤 Stage 5에서 실행한다.
