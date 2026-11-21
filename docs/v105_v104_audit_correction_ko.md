# ProtoMind Track B v0.10.4 사전 감사 및 과학적 정정 문서 (v0.10.5 Phase 1)

본 문서는 v0.10.5 본 연구 시작에 앞서 기준 커밋 `1b3187642232c6d1ce8b5aac2256071b31eeebec`(`research/ag-blind-compositional-v104`)의 사전등록 기준(`docs/v104_confirmation_freeze.json`), 실제 확인 결과(`results/v104_confirmation/analysis.json`), 무결성 검증(`results/v104_confirmation/integrity.json`) 및 기존 보고서(`docs/TRACK_B_V0_10_4_REPORT_KO.md`)를 대조 감사한 결과다. 기존 v0.10.4 원본 문서는 삭제·수정하지 않고 보존하며, 정정된 해석을 별도 병기한다.

---

## 1. H3 사전등록 판정 정정 (3.1절)

### 1.1 원문 사전등록 기준 (`docs/v104_confirmation_freeze.json`)
- **지지 기준 (`support_criteria`)**: `mean_diff(R@128 vs mscep_nsp_no_chain) > 0 and mean_diff(R@128 vs mscep_nsp_no_surprise) > 0, and Post-ABC pooled success >= both ablations.`
- **반증 기준 (`falsification_criteria`)**: `Both ablations match or beat mscep_no_self_pump on R@128 and Post-ABC success.`

### 1.2 실제 확인 관측치 (`N = 24` 독립 환경)
- `mscep_no_self_pump` vs `mscep_nsp_no_chain`: `R@112 diff = -0.0119 (p = 0.727)`, `R@128 diff = 0.0000 (p = 1.000)`, `Post-ABC pooled = 80.0% vs 80.0%`, `TotCPU diff = +3.99s (p = 0.00002)`.
- `mscep_no_self_pump` vs `mscep_nsp_no_surprise`: `R@112 diff = +0.0536 (p = 0.0467)`, `R@128 diff = +0.0595 (p = 0.0867)`, `Post-ABC pooled = 80.0% vs 60.0%`.

### 1.3 기존 판정과 정정된 판정의 병기

| 항목 | 기존 v0.10.4 보고서 서술 | 정정된 엄격 판정 (v0.10.5 감사) |
|---|---|---|
| **H3 결합 가설 지지 여부** | 지지 실패 | **사전등록 지지 기준 미충족** (`R@128 vs no_chain = 0.0000`, `> 0` 미충족) |
| **H3 결합 가설 반증 여부** | "결합 가설 반증(FALSIFIED)"으로 표기 | **사전등록 반증 기준도 미충족** — 반증 기준은 **두 절제(`no_chain`, `no_surprise`) 모두** 주후보와 동등 이상일 것을 요구했으나, `no_surprise`는 `R@128 -5.95%p`, `Post -20.0%p`로 명확히 열등했음. 따라서 엄격한 사전등록 결합 판정은 **"미결(INCONCLUSIVE — 지지·반증 기준 모두 미충족)"**임. |
| **잔차 서프라이즈 개별 기여** | 강력 지지 | **사후 개별 요인 분석상 긍정적 신호** (`R@112 +5.36%p, p=0.0467`; `R@128 +5.95%p, p=0.0867`; `Post +20.0%p`). 단, 다중비교 보정 전 비보정 $p$값임을 명시. |
| **라이브 관계 연쇄 개별 기여** | 반증됨 | **사후 개별 요인 분석상 긍정적 근거 부재** (`R@112 -1.19%p, p=0.727`; `R@128 0.00%p, p=1.000`; `TotCPU +3.99s`). **중요**: `p > 0.05` 자체는 두 정책의 동등성 증명이 아니므로, v0.10.5 연구 A에서 신규 환경과 사전등록 비열등성(Non-Inferiority) 한계로 정식 검증해야 함. |

---

## 2. 통계 독립성 및 다중 비교 감사 (3.2절)

- **독립 반복 단위 준수**: v0.10.4의 `paired_comparisons`는 168개 관계가 아니라 `N = 24`개 환경별 대응 차이를 단위로 계산했다(군집 구조 준수 확인).
- **다중 비교 보정 보완 필요**: v0.10.4는 8개 비교 쌍 × 다수 지표에 대해 비보정 양측 $p$값을 보고했다. 만약 `R@112`의 3개 핵심 대조(`vs passive_random` $p=0.0378$, `vs balanced_pair_explore` $p=0.0051$, `vs balanced_pair_2x_grow_cpu` $p=0.0051$)에 Holm-Bonferroni 보정을 적용하면 각각 $p_{\text{Holm}} = 0.0378, 0.0153, 0.0153$으로 모두 `< 0.05`를 유지한다. 반면 8개 전체 비교로 확장하면 `vs passive_random`($p=0.0378$)과 `vs no_surprise`($p=0.0467$)는 가족별 오차(FWER) 보정 시 `> 0.05`로 올라간다.
- **v0.10.5 설계 반영**: 1차 지표(Primary Endpoints)와 2차 지표(Secondary Endpoints)를 동결 전 엄격히 분리하고, 1차 비교군에 Holm-Bonferroni 보정을 사전등록한다.

---

## 3. `verified: true` 무결성 검증 범위 감사 (3.3절)

`tools/v104_verify.py --confirmation`이 반환한 `verified: true`가 **검증하는 범위**와 **검증하지 않는 범위**를 명확히 분리한다.

| 구분 | 구체적 내용 |
|---|---|
| **검증한 범위 (실행·암호·물리 무결성)** | ① 동결 코드 해시 일치(`a9c0b067923e...`), ② 동결 매니페스트 및 24개 확인 시드 파일 SHA-256 일치, ③ 216개 실행 완주(`done=144`, `real_transitions=2,304`, `train_rows=36,864`), ④ 648개 체크포인트 SHA-256 일치, ⑤ 5,616개 계획·대조 궤적의 `BlindWorld` 물리 리플레이 비트 단위 일치, ⑥ 모든 승인 사건의 `fit_ids`/`hold_ids` 완전 분리, ⑦ 비자기 정책의 `self_transitions == 0` 검증, ⑧ 오라클 적격성 독립 재계산. |
| **검증하지 않는 범위 (과학적·통계적 추론)** | ① 표본 외 일반화 우월성 또는 비열등성, ② 다중비교 통제 하의 통계적 유의성, ③ 가설 판정 문장의 논리적 정확성(예: 위 H3 결합 판정 오류), ④ `old MSE` 상승 원인(망각 vs 비활성 관계 오발화). |
