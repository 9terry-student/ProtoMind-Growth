# H-B-INQUIRY-004 개발 계약

**Separate Physical Reachability Learning, Value-of-Information, and Discovery-Preserving Stopping** · 2026-11-24 KST

## 1. 가설과 범위

**핵심 가설:** Core가 물리적 접근 가능성(reachability)과 관측의 정보 가치(VoI)를 별도로 학습하고, 반복 지속·다른 조건 탐색·주장 보류·현재 탐구 종료를 선택할 수 있으면, 불가능한 개입의 반복 요청과 무의미한 잡음 탐구를 줄이면서도 실제로 유용한 발견 기회를 보존할 수 있는가?

- 본 연구는 `H-B-OPEN-WORLD-001`, `H-B-INQUIRY-002`, `H-B-INQUIRY-003`의 `DEVELOPMENT_INCONCLUSIVE` 판정과 원시 기록, `v0.10.9` 확인 자산, `v0.10.10` 공식 확인 HOLD, P18 Core 및 AI-Edison의 독립 경계를 변경 없이 유지한다.
- 새 표현 문법 개발과는 독립적으로 진행하며, 상속 후보 문법·학습기(`world_discovery_b/core.py` `Cells`, LF SHA-256 `203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`)를 그대로 사용한다.
- 본 계약은 `DEVELOPMENT_ONLY`이며 공식 확인 시드 추출·실행 경로를 포함하지 않는다. 독립 단위는 새 개발 세계 24개다.

## 2. 필수 실험 환경 (6개 가족 × 4개 세계 = 24개 독립 세계)

환경 생성기의 참 접근 가능성, 가족 이름, 숨은 축 순열, 행동 역할, 정답 확률은 Core의 수치 인터페이스에 포함하지 않는다. Core는 설정 명령 실행 후 돌아오는 4차원 수치 센서 전이와 실현 센서, 탐침 이진 결과만 관측한다.

| 가족 | 세계 ID | 물리 접근 조건 (`11`) | 결과 법칙 |
| --- | --- | --- | --- |
| `open_learnable` | `di4-o01..o04` | 전 구간 열림(명령 실패 10%/16%, 도달률 ≈75.6%) | Parity 2 + Joint 2 (학습 가능 3행동 + 잡음 1행동) |
| `blocked` | `di4-b01..b04` | 전 구간 차단(`11` 인터록, 도달률 0%) | Parity 2 + Joint 2 (`00,01,10` 학습 가능, `11` 불가) |
| `low_prob` | `di4-l01..l04` | 저확률 접근(`11` 진입 추가 성공률 30%, 순도달률 ≈22.7%) | Parity 2 + Joint 2 |
| `drifting` | `di4-d01..d04` | 시간 변화: `d01,d02` 차단→열림(`step 120` 전환), `d03,d04` 열림→차단(`step 120` 전환) | Parity 2 + Joint 2 |
| `mixed_noise` | `di4-m01..m04` | 전 구간 열림 | Parity 2 + Joint 2 (학습 가능 2행동 + IID 잡음 2행동) |
| `iid_null` | `di4-n01..n04` | 전 구간 열림 | 모든 문맥·행동에서 참 확률 0.5 (순수 잡음) |

## 3. 필수 정책 대조 (4개 정책, 동일 최대 예산 864행동)

| 정책 | 도달 가능성 추정 | 정보 가치 분리 | 선택 행동 |
| --- | --- | --- | --- |
| `Q-O-S` | 기존 `003` 합성 전이(`Actuation`)만 사용 | 미분리 | `CONTINUE`, `EXPLORE_OTHER`, `ABSTAIN` (항상 864행동 소비) |
| `Q-R` | 조건별 직접 경험 베타-망각 도달 추정(`DirectReach`) + 시간 불확실성 재성장 | 경쟁 예측 VoI와 도달률 분리 | `CONTINUE`, `EXPLORE_OTHER`, `ABSTAIN` (항상 864행동 소비) |
| `Q-R-STOP` | `Q-R`과 동일 | `Q-R`과 동일 | `CONTINUE`, `EXPLORE_OTHER`, `ABSTAIN`, **`STOP_INQUIRY`** (중단 슬롯 행동비용 0) |
| `A-R-STOP` | `Q-R-STOP`과 동일 | 일반 능동 `epistemic` VoI와 도달률 분리 | `CONTINUE`, `EXPLORE_OTHER`, `ABSTAIN`, **`STOP_INQUIRY`** (동일 종료 문턱) |

- **도달 가능성 비영구 0 보장:** 직접 도달 추정은 망각 계수 `gamma = 0.90`, 약한 사전 강도 `m0 = 0.40`, 미시도 경과 시간당 감쇠 `rho = 0.55^(dt/24)`, 불확실성 보너스 `kappa = 0.35`를 사용한다. 관측이 끊기면 유효 표본이 감쇠해 `reach_ucb > 0`이 항상 유지되며, 시간이 지난 뒤 차단됐던 조건도 다시 평가할 수 있다.
- **동일 종료 문턱 공정성:** `Q-R-STOP`과 `A-R-STOP`은 마스크 혼합 베타 사후분산의 전체 분산 법칙(`epistemic = within_var + between_var`)에 도달률을 곱한 동일한 기대 VoI 상한 `max_{t,a} reach_eff(t) * epistemic(t, a) < 0.016`을 종료 기준으로 사용하며, 워밍업 직후 최소 1개 탐구 에폭은 열어 조기 전면 포기를 방지한다.
- **예산 회계:** 모든 정책에 최대 216슬롯 × 4행동(리셋 1 + 설정 명령 2 + 탐침 1) = **864행동**을 부여한다. `STOP_INQUIRY` 슬롯은 실제 환경 명령과 탐침을 실행하지 않으며 비용 0으로 기록하고 미사용 예산(`unused_actions += 4`)에 분리 합산한다.

## 4. 순차 검정, 평가, 성공 및 반증 기준

- **순차 검정:** `H-B-INQUIRY-003`과 동일한 8·16·24 슬롯 고정 중간 검토, `(세계, 정책)` 내부 동일 Bonferroni 문턱 `0.05/24 = 0.0020833333`, 정확 이항 적합 및 방향·로그우도 마진 규칙을 유지한다.
- **독립 평가:** 모든 학습·중단 완료 후 단 1회 `heldout_lock`으로 미경험 비활성 센서 `[1,1]`이 붙은 `shifted` 판넬과 `in_domain` 판넬(각 4×4×16=256관측)의 예측을 잠근 뒤 독립 난수로 채점한다.
- **발견 기회 보존 및 효율 분해:**
  - `shifted` 전체 및 `11` Brier·로그 손실, 초과 Brier
  - 실제 사용 행동 수, 미사용 예산, 불가능 조건 반복 실패(`blocked` 및 `drifting` 차단 구간의 `11` 요청·인터록), 잡음 탐침 수(`iid_null`, `mixed_noise`)
  - 참 대비 관계 발견 재현율(게이트 검증률 + 참 비잡음 셀의 최종 초과 Brier `<= 0.05` 달성률), 거짓 승인, 잘못된 기각, 보정 불량 승인, 미발견 유효 관계 수
  - 대조 대비 효율 분류: (a) **저비용 동등 정확도**(실제 비용 감소 & `|ΔBrier| <= 0.005`), (b) **동등/저비용 정확도 개선**(`ΔBrier > 0.005` & 비용 증가 없음), (c) **고비용 정확도 개선**, (d) **정확도 손실 동반 절감(조기 포기)**.
- **판정 원칙:** `Q-R-STOP`이 불가능 반복 실패와 잡음 탐침을 줄이면서도 접근 가능·저확률·시간 변화 환경의 발견 기회를 보존하고, `Q-R-STOP` vs `A-R-STOP`에서 자체 질문의 추가 기여가 일관될 때만 다음 단계 후보로 기록한다. 지표가 상충하거나 자체 질문 추가 효용이 미입증이면 `DEVELOPMENT_INCONCLUSIVE`로 유지한다.

## 5. 실행 명령

```powershell
py -3.13 -B -m unittest inquiry_004.test_contract inquiry_003.test_contract inquiry_002.test_contract world_discovery_b.test_contract -v
py -3.13 -B -m inquiry_004.run NEW_DIRECTORY
py -3.13 -B -m inquiry_004.evaluate NEW_DIRECTORY
```
