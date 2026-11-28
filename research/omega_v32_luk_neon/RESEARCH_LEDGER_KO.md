# LUK 연구 원장

2026-11-28 KST · Neon · H-OMEGA-LUK-001

## 계보

- **기준.** v3.1 RSL의 연구 변경 `b0cd16bea4fcd8f0c234aa21264327fe852c7e1f`와 통합 기준 `9f25ceefe993ba8ee50146806d0a069d3cc19790`이다. 사전 등록 계보는 `ab9b72c`, `f77ebe8`, `da9f206`, `25e3945`, `3aa904f`, `db16dac`, `30b3ed1`이다. 동결 입력은 Drive `omega_v31_rsl_neon`에서 받았다. GitHub는 이 세션에 연결되지 않았다.
- **플랫폼.** PyTorch를 설치할 수 없어 NumPy float32로 이식했다. 대응 검사는 [verification.json](reports/verification.json)에 있다. v3.1 torch 수치와 합산하지 않았다.
- **봉인 root.** 62001–62012, 72001–72012, 82001–82012, 92001–92012, 94101–94112, 96101–96116, 98101–98116, 101101–101116, 103101–103116과 v3.2 예약 105901–105916은 실행하지 않았다(검증 스크립트가 실행 결과의 모든 root를 검사).

## 사전 고정 기록 (모든 출력 판독 전)

| 시각 (KST) | 대상 | 기록 |
| --- | --- | --- |
| 15:32 | 전체 계약, A 계약, `dual_luk.py`, NumPy Core | `runs/FREEZE_A.sha256` |
| 15:40 | A 분석 스크립트의 JSON bool 직렬화 수정(통계 로직 불변) | 같은 파일 |
| 15:41 | 계보 재획득, 비용 분해 코드 | `runs/FREEZE_A2_E1.sha256` |
| 15:43 | C 계약, oracle 코드 | `runs/FREEZE_C.sha256` |
| ~15:46 | oracle 생애 끝 검열 버그 수정(출력 전) | 같은 파일 |
| ~15:49 | **첫 oracle 출력 무효**: Adam 사본이 원 후보를 가리켜 5/16 자연 생애가 오염됨. 수정 후 재실행. 무효 출력은 `runs/oracleC001_INVALID_optimizer_alias`에 보존하고 쓰지 않음 | 같은 파일 |
| 15:52 | 생애 계약(`LIFETIME_CONTRACT.json`) | `runs/FREEZE_E.sha256` |
| 15:54 | 부록 A: ProbeGate 검증 탈락, ProbeChoose 탐색 부록 등록, 동결 목표 | 같은 파일 |
| 15:56 | G 계약 | `runs/FREEZE_G.sha256` |
| 16:02 | 부록 B: 독립 재현 root·arm | `runs/FREEZE_E.sha256` |
| 16:07 | G002 후속 계약(G001 Null 실패 뒤, 판정 규칙만 교체) | `runs/FREEZE_G.sha256` |

- **분석 스크립트 수정.** `analyze_life.py`는 원래 등록된 ProbeGate 대신 ProbeChoose에 같은 기준을 적용하도록 바꿨다. 판정 기준식은 바꾸지 않았다.
- **`core_luk.py` 해시 변화.** 15:50 무렵 백본 접근을 훅으로 바꿨다. v3.1 대응 재생에서 사건 열과 NLL이 동일함을 확인했다. C001 재실행은 시작 시점의 import 때문에 이전 판을 썼고, C002 이후는 새 판을 썼다. 두 판의 결과는 동일하다.
- **시각 주석 정정.** 원장 초안에서 수정 시각을 16:00, 16:05로 잘못 적었던 것을 실제 시각(~15:46, ~15:49)으로 정정했다.

## 실행 목록

| 실행 | 단위 | 목적 |
| --- | ---: | --- |
| parity | 44 생애 | v3.1 torch 생애 재생 대응 |
| dualA001 | 30 지식 × 5 과제 × 3 seed | A1 예측·학습 가치 분해 |
| lineageA002 | 12 자식 | A2/A3 계보 재획득과 개입 시점 |
| costE001 | 96 생애 | E1 비용 분해(v3.1 rank root, 6 arm) |
| oracleC001 | 16 생애, 88 제안 | C 교정(v3.1 rank root) |
| oracleC002_validation | 16 생애, 82 제안 | C 신규 root 검증(105101–105108) |
| calib | 24 생애 | 목표 동결(WarmGRU) |
| lifeE001 | 36 단위 × 9 arm | 탐색 생애(105201–105212) |
| nullE001 | 16 단위 × 3 arm | strict Null, mixed(105401–105408) |
| repE002 | 48 단위 × 8 arm | 독립 재현(105301–105316) |
| inquiryG001/G002 | 28 단위 × 2 | 질문 실험과 보정 후속 |
| checkpoints | 252 생애 | LateRank·ProbeChoose·LearnUse 결정적 재실행과 체크포인트(지식 98개) |

탐색과 재현은 합산하지 않았다. 같은 root를 다시 쓴 진단(A2, E1, C001)은 본실험 표본 수에 더하지 않았다.

## 보존 자료

- 문서: [결과](RESULTS_KO.md) · [수학 명세](MATH_KO.md) · [v3.1 감사](V31_AUDIT_KO.md) · [비용 병목](COST_BOTTLENECK_KO.md)
- 계약: [전체 계약](OMEGA_V32_LUK_DEV_CONTRACT.json) · [A](contracts/DUAL_UTILITY_CONTRACT.json) · [C](contracts/UTILITY_PREDICTION_CONTRACT.json) · [생애와 부록](contracts/LIFETIME_CONTRACT.json) · [G](contracts/INQUIRY_CONTRACT.json) · [G 후속](contracts/INQUIRY_FOLLOWUP_CONTRACT.json) · [목표](TARGETS_FROZEN.json)
- 보고서·자료: `reports/` 집계 · `LUK_CPU_DEV.zip` 원시 자료 · `LUK_CHECKPOINTS.zip` 체크포인트와 계보 · [SHA-256](SHA256_MANIFEST.json)
