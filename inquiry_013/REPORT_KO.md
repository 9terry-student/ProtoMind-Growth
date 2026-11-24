# H-B-INQUIRY-013 개발 결과

2026-11-24 KST · Coverage and Evidence Weighting in Concept Revision · **DEVELOPMENT_INCONCLUSIVE**

## 1. 역인계 감사 및 실행 무결성

Codex 사용 한도 초과 이후 Antigravity가 `inquiry_013_track_b`(브랜치 `development/track-b-inquiry-013-20261124`)를 역인계해 원시 상태를 감사했다. 인계 시점 HEAD는 012 결과 커밋(`25b8033608bd27a1a159497dd050011e9fd2fb20`)이었고, 작업트리에는 Codex가 작성한 미추적 초안 5건(`contract.json`, `CONTRACT_KO.md`, `policy.py`, `run.py`, `evaluate.py`)과 `inquiry_013_delivery/collector.template`만 존재했다. `di13-*` 원시 수집 파일, `test_contract.py`, 사전 커밋, CPU 브로커 리스 기록은 모두 0건이었다.

기존 001–012 자산, `world_discovery_b/core.py`(LF SHA-256 `203169c3c7b8260a269e3ecc18ee7e915b14523adab1451b49aba4f9ad41bed4`), P01–P18 헌장, v0.10.10 `DRAFT_NOT_FROZEN` / `NOT_DRAWN` 및 공식 확인 `HOLD`를 변경하지 않았다. `inquiry_013/test_contract.py`를 작성해 010–013 회귀·계약 테스트 10/10 통과를 확인한 뒤, `run.py` 브로커 주체를 `antigravity-track-b-inquiry-013`으로 정정하고 모든 수집 전 사전 커밋 `ca04dd8c9e384b1a2ad010aae1b4808fb424810c`으로 6개 핀 파일을 동결했다.

## 2. 주 판정 및 봉인 평가 결과

독립 개발 세계 12개(`target_follows` 4, `target_retains` 4, `iid_shift` 4)를 신규 수집(`development-01`)하고 독립 평가기로 해시 체인, 사전 잠금, 개입 경로, 점수 및 자원 영수증을 검산했다. 추정의 독립 단위는 세계다. 사전 계약 주 조건(`STRATIFIED/WEIGHTED/SCREEN`이 구조적 8세계 평균 로그 손실에서 `STRATIFIED/UNWEIGHTED/SCREEN`과 `RANDOM/UNWEIGHTED/SCREEN`을 각각 0.005 이상 개선, Brier 동등 이하, 구조적 악화 채택 및 IID Null 재사용 승인 비증가)은 **미충족(`contract_condition_met = false`)**이며 최종 판정은 **`DEVELOPMENT_INCONCLUSIVE`**다.

### 구조적 8세계 평균 (`target_follows` 4 + `target_retains` 4)

| 정책 (탐침 / 가중 / 게이트) | 봉인 Brier | 봉인 로그 손실 | 채택 수(/16) | 유용 보류 | 악화 채택(harm) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `STRATIFIED/WEIGHTED/SCREEN` (주 처치) | 0.128736 | 0.429248 | 7 | 1 | 0 |
| `STRATIFIED/UNWEIGHTED/SCREEN` | **0.126485** | **0.423619** | 8 | 0 | 0 |
| `RANDOM/UNWEIGHTED/SCREEN` | 0.131922 | 0.435099 | 7 | 1 | 0 |
| `TOP_GAP/UNWEIGHTED/SCREEN` | 0.131922 | 0.435099 | 7 | 1 | 0 |
| `STRATIFIED/WEIGHTED/ALL` (진단) | 0.126485 | 0.423619 | 8 | 0 | 0 |
| `STRATIFIED/UNWEIGHTED/ALL` (진단) | 0.126485 | 0.423619 | 8 | 0 | 0 |
| `RANDOM/UNWEIGHTED/ALL` (진단) | 0.131922 | 0.435099 | 7 | 1 | 0 |
| `TOP_GAP/UNWEIGHTED/ALL` (진단) | 0.131922 | 0.435099 | 7 | 1 | 0 |
| 참고: `ALWAYS_RAW` (0단계 원시 고정) | 0.224011 | 0.690018 | — | — | — |
| 참고: `ALWAYS_ARCHIVE` | 0.187232 | 0.609270 | — | — | — |
| 참고: `ALWAYS_REMAP` | 0.178902 | 0.576453 | — | — | — |
| 참고: `UNIFORM_0.5` | 0.250000 | 0.693147 | — | — | — |

### 가족별 분리 결과 (`SCREEN` 기준 및 주요 대조)

| 정책 | 추종(4세계) Brier / LL | 유지(4세계) Brier / LL | IID Null(4세계) Brier / LL | IID 승인(/8) | IID harm |
| --- | ---: | ---: | ---: | ---: | ---: |
| `STRATIFIED/WEIGHTED/SCREEN` | 0.157738 / 0.502673 | 0.099734 / 0.355824 | 0.346840 / 1.023407 | **2** | **1** |
| `STRATIFIED/UNWEIGHTED/SCREEN` | 0.153237 / 0.491415 | 0.099734 / 0.355824 | 0.342037 / 1.010214 | 1 | 0 |
| `RANDOM/UNWEIGHTED/SCREEN` | 0.153237 / 0.491415 | 0.110607 / 0.378782 | 0.342037 / 1.010214 | 1 | 0 |
| `TOP_GAP/UNWEIGHTED/SCREEN` | 0.153237 / 0.491415 | 0.110607 / 0.378782 | 0.344672 / 1.020285 | 0 | 0 |
| `STRATIFIED/WEIGHTED/ALL` | 0.153237 / 0.491415 | 0.099734 / 0.355824 | 0.354672 / 1.049692 | 3 | 2 |
| `ALWAYS_RAW` | 0.258724 / 0.769309 | 0.189298 / 0.610727 | 0.344672 / 1.020285 | — | — |
| `UNIFORM_0.5` | 0.250000 / 0.693147 | 0.250000 / 0.693147 | **0.250000 / 0.693147** | — | — |

## 3. 10개 독립 과학 검증 항목 감사

1. **실제 행동 경로 차이 확인**: 24개 대상 전체(후보 보유 16개 + 후보 부재 8개)에서 `RANDOM`, `STRATIFIED`, `TOP_GAP`의 24개 선택 문맥 집합이 서로 달랐다(쌍별 차이 24/24). 후보 보유 대상에서 평균 후보 격차는 `target_follows` `0.346 → 0.465 → 0.579`, `target_retains` `0.180 → 0.284 → 0.345`, `iid_shift` `0.296 → 0.437 → 0.518`로 단조 증가했다.
2. **문맥 선택 vs 역확률 가중 보정의 인과 분리**: 비가중 추정으로 고정하고 선택 정책만 바꾸면 `STRATIFIED/UNWEIGHTED/SCREEN`이 `RANDOM`·`TOP_GAP`보다 구조적 8세계 로그 손실을 `-0.011479`(1승 7무 0패, `di13-r03` 대상 3에서 `ARCHIVE` 채택), Brier를 `-0.005436` 개선했다. 반면 동일 층화 표본에서 가중치만 추가하면(`WEIGHTED` vs `UNWEIGHTED`) 구조적 로그 손실이 `+0.005629`(0승 7무 1패), Brier가 `+0.002251` 악화됐고, `iid_shift` 오승인(1→2)과 harm(0→1)도 늘었다. 즉, 이 표본에서 관찰된 이득은 층화 표집 자체에서 왔으며 역확률 가중치는 오히려 성능을 악화시켰다.
3. **선택 확률 0 문맥 처리**: `TOP_GAP`은 접근 가능 44개 문맥 중 상위 24개만 결정론적으로 뽑아 하위 20개 문맥의 선택 확률이 0이다. 코드와 평가기는 `TOP_GAP`에 `high_fraction = None`을 부여해 역확률 보정을 정의하지 않았으며(`UNWEIGHTED`만 산출), 층화 표집에서만 양의 포함 확률(`screen`: 상반부 6/22, 하반부 2/22; `verify`: 상반부 12/22, 하반부 4/22)을 보장했다.
4. **역확률 가중치 분산 팽창 및 유효 표본 크기($n_{\text{eff}}$)**: 상·하반부 모집단 크기 $N_H = N_L = 22$에 대해 역확률 가중치 비는 $w_L / w_H = 3.00:1$이다. Kish 유효 표본 크기는 `screen`에서 $n=8 \to n_{\text{eff}}=6.00$(75.0%), `verify`에서 $n=16 \to n_{\text{eff}}=12.00$(75.0%)으로 25% 감소한다. 후보 30건에서 `WEIGHTED - UNWEIGHTED` 차이의 표준편차는 `screen` `0.1596`(최대 절댓값 `0.4590`), `verify` `0.1762`(최대 절댓값 `0.3896`)에 달했다.
   - **반례 A (`di13-f02` 대상 3, `target_follows`)**: 봉인 로그 손실 `RAW 0.403` vs `REMAP 0.313`. 동일 8회 `screen` 관측에서 비가중 이득은 `+0.03370`(통과)이었으나 하반부 2표본 3배 가중으로 `+0.01901`(문턱 `0.02` 미만)으로 떨어져 진짜 `REMAP`을 보류했다(동일 `verify` 16회에서는 가중 이득이 `+0.13428`로 오히려 더 컸다).
   - **반례 B (`di13-n01` 대상 3, `iid_shift`)**: 봉인 로그 손실 `RAW 1.024` vs `REMAP 1.130`(유해). 동일 16회 `verify` 관측에서 비가중은 `-0.0840`으로 기각했으나 가중 보정은 `+0.2056`으로 뒤집어 오승인 및 실제 harm(`+0.106`)을 발생시켰다.
5. **절단/정규화 편향 여부**: 층화 표집의 포함 확률이 엄격히 양수이고 표본 가중치 합 $\sum_{i \in S} (1/\pi_i) = N_H + N_L = 44$로 정확히 일치하므로 가중치 절단(0건)과 자기정규화(Hajek vs Horvitz-Thompson) 편향이 없다. 단, 이 불편성은 접근 가능 44개 문맥(`world.live`) 균등 분포에 대한 것이며, 봉인 20개 문맥(`world.sealed`)과의 유한 표본 분포 차이는 남는다.
6. **선별(`screen`)과 확정 검증(`verify`) 분리**: 원시 저널 감사 결과 모든 72개 계획(12세계×2대상×3탐침)에서 `screen`(8회)과 `verify`(16회) 문맥이 완전히 서로소였다. 반면 동일 16회 기록에서 선택과 검증을 동시에 수행한 진단 규칙 `ALL`은 `iid_shift`에서 모든 탐침의 오승인을 3/8건(harm 1–2건)으로 급증시켜 단계 분리의 필요성을 확인했다.
7. **가족 분리 및 진짜 IID Null에서 드러난 구조적 결함**: 원천 추종·이전 유지·IID Null이 분리되었다. 특히 진짜 Bernoulli(0.5) `iid_shift`에서 0단계 학습이 끝난 `RAW` 자체가 붕괴된 극단 예측(Brier `0.344672`, 로그 손실 `1.020285`)을 유지하기 때문에, **반례 C (`di13-n04` 대상 2)**처럼 `REMAP`(로그 손실 `1.205`)이 더 크게 붕괴된 `RAW`(`1.285`)보다 상대적으로 덜 나쁘다는 이유만으로 `RANDOM`·`STRATIFIED`가 모두 `REMAP`을 오승인했다. `UNIFORM_0.5`(Brier `0.250000`, 로그 손실 `0.693147`)가 모든 0단계 모델(`RAW`/`ARCHIVE`/`REMAP`)보다 로그 손실에서 `0.327` 이상 압도적으로 우수함에도 현재 아키텍처는 무정보/보류 기준선이나 새 증거 기반 개념 수정을 경쟁 설명으로 두지 못했다.
8. **유용 보류 vs 오승인 동시 보고**: 구조적 16대상 중 8대상은 0단계에서 구조 후보 자체가 0건(`structure_candidates = 0`)이었다. 후보 보유 8대상 중 `STRATIFIED/UNWEIGHTED/SCREEN`은 8/8 채택(유용 보류 0, harm 0), `STRATIFIED/WEIGHTED/SCREEN`은 7/8 채택(유용 보류 1: `di13-f02` 대상 3, harm 0), `RANDOM`·`TOP_GAP`은 7/8 채택(유용 보류 1: `di13-r03` 대상 3, harm 0)이었다. `iid_shift` 8대상은 모두 후보 2건을 보유했고, `SCREEN` 오승인은 `TOP_GAP 0`, `RANDOM 1`, `STRATIFIED/UNWEIGHTED 1`, `STRATIFIED/WEIGHTED 2`(harm 1)였다.
9. **봉인 Brier 및 로그 손실 병행 검증**: 구조적 8세계 짝비교에서 `STRATIFIED/WEIGHTED/SCREEN` 대 `STRATIFIED/UNWEIGHTED/SCREEN`은 로그 손실 `+0.005629`(0승 7무 1패)·Brier `+0.002251` 악화, 대 `RANDOM/UNWEIGHTED/SCREEN`은 로그 손실 `-0.005850`(1승 6무 1패)·Brier `-0.003185` 개선으로 주 계약 조건을 통과하지 못했다.
10. **실제 행동 비용 및 CPU 계측**: 공통 0·1단계 학습 4,992회 + 탐침 3종 각 576회(합계 1,728회) = 총 물리 설정 6,720회, 관측 6,720회. 12개 워커 CPU 합계 `1.09375`초, 최고 워커 RSS `16,814,080` 바이트(16.04 MiB), 브로커 계측 수집 총 CPU `1.9375`초(리스 `f185a1eeb11d4b76b42cf00ddd139a90`, `RELEASED`), 독립 평가 CPU `0.140625`초. 봉인 결과 누출 `0`건.

## 4. 출처 경계 및 다음 연구 방향 (`H-B-INQUIRY-014`)

- **인간 선험 / 외부 설계**: 수치 센서·행동 인터페이스, 010 학습기·문법, 층화 비율(`[6,2]/[12,4]`), 역확률 추정식, 평가 세계 생성기 및 시드. Core가 관측만으로 결정한 것은 원천·대상 조건부 확률표와 정책 규칙에 따른 후보 선택이다.
- **011–013 정체 돌파를 위한 다음 가설 (`H-B-INQUIRY-014`)**: 011–013은 모두 0단계 고정 후보(`RAW`/`ARCHIVE`/`REMAP`)의 사후 선택 게이트만 미세 조정했고, (a) 0단계 가설이 모두 붕괴한 `iid_shift`에서 무정보 가설(`NULL`)이나 신규 적응을 택하지 못하고 로그 손실 `1.01+`에 머무르는 한계, (b) 대상 법칙이 부분적으로 바뀌거나 반례 영역이 생겼을 때 실패한 가설에서 유효 범위(scope)를 구출하고 새 개념/센서와 결합해 수정하는 능력의 부재, (c) 학습에서 본 적 없는 진짜 미경험 개념 출력 조합으로의 조합 외삽(compositional extrapolation) 미검증이라는 세 병목을 드러냈다. 014에서는 검증 게이트 미세 조정을 종료하고, **경쟁 설명의 공존, 반례 기반 범위 한정 및 개념 수정·재합성, 진짜 미경험 조합 외삽**을 검증하는 실험으로 전환한다. 공식 확인 시드 추출과 실행은 모두 0회다.
