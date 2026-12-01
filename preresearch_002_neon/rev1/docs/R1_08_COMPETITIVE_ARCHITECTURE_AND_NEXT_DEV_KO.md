# R1-08 — Competitive Architecture Comparison (Opus RKL-3 / Rev 0 QOL / Candidates) and Next DEV Roadmap

본 문서는 Revision 1에서 정식화한 **`NOUS-QJEPA`**를 (1) 병렬 독립 연구인 **Claude Code Opus `FOUNDATION-013` (`RKL-3`)**, (2) 선행 **Rev 0 `NOUS-QOL`**, 그리고 (3) 기타 JEPA 계열 후보와 객관적으로 비교한다. R013에 대해서는 **완전 비간섭 읽기 전용 스냅샷(2026-12-01 관찰)**만 참조했으며 어떤 파일이나 실행도 변경하지 않았다.

---

## 1. 병렬 연구 Opus `RKL-3` (`FOUNDATION-013`)와의 독립 비교

읽기 전용 점검 기준(`C:\Users\Home1\NOUS_R013\repo\R013_EXECUTION_STATE.json`, `code/rkl3/`), Opus의 `RKL-3`는 `RKL-2`를 동결 계승한 뒤 **이산 인수 단어 대수(`algebra.py`: 지연 거듭제곱·1차 극점 단어 + 프로필 헤시안), 이산 생성 스키마 문법(`schema.py`), 포함 사전 결합 `KSE`(`kse3.py`), 비선형 사건 게이트/곱 훅(`nonlin.py`)**을 구축해 대규모 CPU 실험(중간 완료 Exp M 84/84: `kal/fresh 0.859 SUP_SMALL`, `kal/rkl2 0.519 SUPPORT`, `kal/kal_rand 0.842 SUPPORT`, `kal/kal_flat 1.04 UNRES`)을 수행 중이다.

| 비교 축 | Opus `RKL-3` (`FOUNDATION-013`, 읽기 전용) | Rev 0 `NOUS-QOL` | **Rev 1 `NOUS-QJEPA` (Antigravity Neon)** |
|---|---|---|---|
| **핵심 철학** | 동결 `RKL-2` 위 이산 인수 단어·문법 스키마·포함 사전 확장 | 좌표 불변 몫공간 + 쌍선형 대수 + `HSS-KSE` + 4종 간선 DAG | **행동-인과/C-JEPA + 조건부 혁신 VISReg 잠재 섬유 다발 + 교정 QOL 단일 에너지 통합** |
| **관측·표현 전제** | 채널 분리(`u, y`) + 고정 FIR 창 LTI 가환반군 (Category A 강함) | 채널 분리 + 고정 FIR/2차 특징 + onset/tail 단축 (Category A 잔존) | **무라벨 혼합 감각 스트림 진입 가능(`R1-V1`)**; 비선형 감각은 §18 신경 $E_\theta$로 자연 확장 |
| **신뢰 보정 & 다중성** | 포함 사전 결합 `KSE` (`kse3.py`) | 고정 부분공간 `BF` + `tau0` 프로파일 최대화 | **`tau0` 정확 주변화 `HSS-KSE-R1`** + 정규화 사전 총량 + Huber 강건 모드 (`FA 0.0%`) |
| **상위 스키마 표현** | 이산 인수 단어 문법 (`schema.py`) | 연속 스키마 다양체 (선형 부분공간) | 연속 스키마 다양체 + **이종 센서 불변 스펙트럼 법칙** (`R1-V3` 오차 `0.063`) |
| **반증 및 지식 수정** | 개념 개정/반증 전파(Exp R 진행 중, Exp M 감사 `false revs 7.9/11.1`) | 4종 간선 DAG (6대 구현 결함 + `tanh` 비대칭 오류) | **분포 무가정 Affine/Catoni e-과정** + 6대 결함 교정 4종 간선 자율 DAG + **형제 실전 재보정 + $z^{\text{free}}$ 해동** |
| **비선형성 확장** | `nonlin.py` (`_extra_cands` 훅으로 증류 우회) | 고정 2차 크로네커 특징 | **지식 게이팅 예측기** $F_{\mathcal{K}} + G_{\mathcal{K}} \odot P_\phi(z^{\text{free}}, a)$ + C-JEPA 결합 마스킹 |
| **현재 강점** | LTI 이산 자연 체인에서 R012 대비 확고한 실증(`kal/rkl2 = 0.519`)과 엄격한 대규모 동결 실행 프로토콜 | 통합 문제의식·연속 스키마·4종 간선·법칙 컴파일의 최초 설계 | **Cold-Start 미지 감각 돌파, 방해자 억제, 수학적 오류 전수 교정, 비선형 신경 JEPA로의 단일 원리 경로** |
| **현재 약점** | LTI 가환 단어 문법이 미지 감각·비선형·비가환 세계로 일반화 불가; `kal/kal_flat = 1.04 UNRES` | 인간 단축 의존(`E2b`), 수학 오류 3건, 6대 DAG 구현 결함 | 범용 인수분해(`GenFQ 0.889`)·이종 전이(`0.912`) 미확증; 비선형 신경 $E_\theta$ 아직 미실행(승인 대기) |

---

## 2. 조건부 통합 가능성과 비양립 경계

두 연구는 서로 복제할 필요가 없으며, 향후 R014+ 통합 시 다음 경계에서 **선택적 계승과 명확한 분리**를 적용해야 한다.
1. **조건부 통합이 유익한 영역**:
   - `RKL-3`의 **엄격한 동결 스냅샷 실행 프로토콜, 에피소드 단위 완전 전향 평가(`exp_ff.py`), 대조군 설계(`kal_rand`, `kal_flat`)**는 `NOUS-QJEPA`의 차기 대규모 DEV 벤치마크 표준으로 그대로 계승할 가치가 크다.
   - `NOUS-QJEPA`가 저차원 LTI-like 잠재 섬유를 결정화한 뒤, 그 결정화된 **1D/2D 잠재 섬유 내부의 대수적 압축기**로 `RKL-3`의 이산 단어/소인수분해 원리를 *선택적 사후 압축기(Category B/D)*로 검토할 수 있다(단, 인간 단축 사전 없이!).
2. **통합해서는 안 되는 비양립 영역**:
   - `RKL-3`의 **원시 채널 FIR 가환반군 전제**와 **`nonlin.py`의 증류 우회 `_extra_cands` 패치**는 `NOUS-QJEPA`의 Cold-Start 잠재 섬유 원리와 정면 충돌하므로 통합하지 않는다.
   - 반대로 Rev 0 `NOUS-QOL`의 **onset/tail 단축 사전, `tanh` e-과정, 클램프 `d_beh`** 역시 영구 폐기한다.

---

## 3. 차기 DEV 로드맵 (비기울기 후속 vs 승인 조건부 신경 DEV)

| 단계 | 성격 | 핵심 목표 | 필요 승인 & 예산 | 성공 / 기각(Falsification) 기준 |
|---|---|---|---|---|
| **Next-DEV-A** (비기울기) | 추가 소규모 비기울기 DEV | (1) 인간 단축 사전 없는 **잠재 연속 스키마 기반 범용 분해** 개선(`GenFQ 0.889 -> < 0.75` 목표), (2) 고차원($D=64$, $n=20$) 및 비선형 다항 혼합에서 `R1-V1` vs Raw 직접 회귀 격차 확정, (3) `R1-V6` 잠재 사고실험 추가로 Within-EIG 대비 95% CI 확정 | 기존 비기울기 범위 내 ($\le 2$ CPU-h) | `GenFQ` CI 상한 $< 0.90$, $D=64$ 하류 NMSE vs Raw $< 0.50$, vs Within-EIG CI 상한 $< 0.90$ |
| **Next-DEV-B** (§18 신경 기울기 — **별도 승인 필수**) | **최초 신경 `NOUS-QJEPA` 검증** | 비선형 워핑(MLP/삼각함수/방사형) + 느린 방해자($\rho=0.985$) 감각 스트림에서 **순환 $E_\theta$ + 게이팅 예측기 + C-JEPA 마스킹 + 조건부 혁신 VISReg + 주변화 HSS-KSE + 4종 간선 자율 반증** 통합 검증 (6개 팔 Arm-0~Arm-5) | **사용자 명시적 승인 필수** (`<= 1.5 GPU-h` / `4 CPU-h`, 최대 2,000 steps/seed) | **H-G1**: 비선형 혼합 참 부분공간 $R^2 \ge 0.80$ (선형 QJEPA $<0.45$, 수동 JEPA $<0.30$); **H-G2**: Arm-4가 Arm-2(지식 없는 C-JEPA) 대비 OOD NMSE $\ge 20\%$ 개선; 미달 시 섬유 결합 가설 기각 |
| **Next-DEV-C** (장기 FKC) | 다중 모달·다중 시간척도 자율 과학 | 비지도 다중 객체/H-JEPA 계층 + 보존 법칙 에너지 + 장기 반사실 사고실험으로 무언어 물리 이론 재귀 구축 | Next-DEV-B 통과 후 별도 설계 | 다생애 누적 학습 가속 + 반증 후 선택 해동 복구 속도 $\ge 2\times$ |
