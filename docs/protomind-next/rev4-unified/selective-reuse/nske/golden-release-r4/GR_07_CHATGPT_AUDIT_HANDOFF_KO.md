# ChatGPT 감사 인계서 — Golden Release 및 실제 R4 연결 준비

2026-11-29 KST · 작성: Claude

## 0. 입력 한계

- **독립 감사 원장을 읽지 못했다.** `NSKE3_CHATGPT_INDEPENDENT_REVIEW_KO.md`(GitHub a6db9130…)는 private 저장소라 이 세션에서 열리지 않았고, Drive 폴더에도 사본이 없었다.
  - 요청서의 지적 목록(§1–4)을 기준으로 반영했다.
  - 원장과 대조해 빠진 항목이 있는지 확인을 바란다.
- **실행 환경:** 이 세션에는 torch가 없다. golden, τ_z CROSS, R4 Kaggle 층은 모두 NOT_EXECUTED다.
- **GitHub:** Claude 측에서 게시할 수 없다.

## 1. 감사 요청 항목과 대응

| 요청 | 대응 | 근거 |
|---|---|---|
| 6 작업 × 2 run, 필수 파일 집합 | 정확한 job 집합과 작업별 4개 파일 | golden11/run_golden.py, validate.py, H06/H07 |
| 수준 배열 key/shape/dtype/유한성 | 22개 key schema | validate.level_schema, H04–H06 |
| identity_alt·replay 레코드 완전성 | 60개와 15개, 유일성, 기존 허용치 | H08–H10 |
| parent trace 누락 | 15 + 15 adapt 호출 | H11 |
| canonical 미포착 vs 누락 | 재바인딩 0은 허용·보고, 재바인딩 > 0인데 포착 0은 실패 | H12, H13 |
| 결과 디렉터리 재사용 금지 | 비어 있지 않으면 거부 | H18 |
| timeout과 비정상 종료 | SINGLE_RUNTIME_FAIL(RUN_ABORTED), 원시 로그 보존 | H16, H17 |
| worker fingerprint와 결정론 | worker 12개의 identity 일치, 스레드·deterministic 설정 | H14, H15 |
| 노트북 전 경로 승인 guard | 모든 셀과 실행기 토큰 | H19, H21 |
| τ_z: 모델 root = 환경 root, 묶음 금지, routing 금지 | CROSS 8모델 × 3환경(remap shim, run_job 무수정). PROXY 대용. family당 단일 임계값 | GR_02, Z01–Z08 |
| R4 adapter | 실제 세계 비트 재현, prefix 전용 모델 입력, 사건 identity, 가중·CV 부호, 중복 방지, arm 동일 경험, 빈 bin·동일 후보, 서명·원장·복구·평가자 격리, 순차 갱신 vs 고정 대조 | GR_03, R01–R14 |
| PD-H4 환경 단위 | 환경 수준 분자/분모, 선형화 u_i = a_i − R₀n_i, 군집 bootstrap-t | GR_04 §2 |
| Rademacher | CALIBRATION_DIAGNOSTIC으로 분리 | GR_04 §3 |
| pooled 비율 비영 경계 | NSKE-3.1 선형화 D − cW | GR_04 §1, N02/N03 |
| 3분류, sham, 3상태 | 라벨 표, H2 필수, SUPPORTED/REFUTED/NOT_DEMONSTRATED | GR_04 §4–6 |

## 2. 특히 판단을 바라는 점

1. **NSKE-3.1의 두 변경**(동률 처리, pooled 선형화)이 "새 판정기 반복 개발" 금지에 저촉되지 않는지 판단을 바란다. 둘 다 감사 요구를 명세로 옮긴 것이다. W가 상수일 때 기존 규칙과 같은 판정을 낸다.
2. **timeout과 비정상 종료의 판정 변경:** v1.0 계약의 INVALID_RUNTIME을 SINGLE_RUNTIME_FAIL(RUN_ABORTED)로 바꿨다. 둘 다 불통과다.
3. **Kaggle live adapter의 가린 prefix 일괄 사전 계산**이 비적응 행동 설계에서 정보 경계를 바꾸지 않는다는 논증을 검토해 주기 바란다.
4. **TAU-Z CROSS의 환경 root 선택:** {276001, 276004, 276007}을 규칙으로 정했다. 비대각 replay를 게이트에서 뺀 것도 함께 검토를 바란다.
5. **PD-H4 정보 충분/불충분 분모:** 평가자 사후 정의이므로 결과 의존 분모 문제가 있다. 두 분모의 합이 전체 cell이 되게 고정한 처리로 충분한지 판단을 바란다.
6. **로컬 층 대용 후보 수준:** 로컬 층의 성공을 R4 연결 성공으로 쓰지 않는다는 표기가 충분한지 확인을 바란다.

## 3. 파일

- **문서:** GR_00(최종 보고서), GR_01–07
- **코드·원시 결과:** GR_08_CODE_AND_RAW_RESULTS.zip
  - golden11/, tauz/, r4/, nb/, code/
  - 시험 결과 JSON과 로그
  - v1.0 원본 해시 목록
- **매니페스트:** GR_09_EVIDENCE_MANIFEST.json
- **노트북 3개:** SR-GOLDEN-1.1, TAU-Z-1, R4-CONNECTION-1

## 4. GitHub 게시 요청

- 게시 위치: `docs/protomind-next/rev4-unified/selective-reuse/nske/golden-release-r4/`
- 게시 대상: GR_00–07, 매니페스트, 노트북 3개
- 게시 후 SHA-256 readback을 요청한다. 대조 기준 해시는 GR_09에 있다.

## 5. 요청하지 않은 것

golden, τ_z, R4 Kaggle, 64 환경 실행과 신규 시드 접근은 요청하지 않는다. 각각 별도 사용자 승인이 필요하다.
